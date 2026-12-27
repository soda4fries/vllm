# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Certified greedy target head for gfx950 at up to four rows.

The released head reads 1.6 GB of BF16 per call. This one reads an INT4 proxy
(433 MB) and rescores only the rows that can still be the maximum.

For head row w, proxy row p, query x and its two-digit approximation y,
the deployed score s and the proxy score a obey

    |s - a| <= |x| (|w - p| + g(K + 8) |w| + g(160) |p|) + |x - y| (1 + g(160)) |p|

with g(n) = n u / (1 - n u), u = 2^-24, from Cauchy-Schwarz and the standard
dot product error bound. Integer digit sums are exact. A rescored row gives a
lower bound T on the maximum. Only rows with a + bound < T are dropped, so
every row that ties the maximum keeps its deployed score and argmax is
unchanged. An invalid query (NaN, infinity, a norm outside the envelope, an
unready proxy) drops nothing, which is the full head.

At TP2 each rank holds half of the rows. T is the larger of the two rescored scores,
so the proof holds for the whole head and the losing rank drops nearly every row. The
ranks then exchange their best rows instead of all scores.
"""

from itertools import product

import numpy as np
import torch

from vllm import envs
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.buffer_utils import UvaBuffer

from .rdna_decode import GFX950

logger = init_logger(__name__)

V, K = 262144, 3072
U = 2.0**-24
ROWS = 64
# Pinned grammar masks. A slot is rewritten SLOTS steps later, and at most
# batch_queue_size (2) steps are in flight.
SLOTS = 4
# Synthetic rejection still samples from the target argmax for greedy requests.
METHODS = ("standard", "synthetic")


def _gamma(n: int) -> float:
    return n * U / (1 - n * U)


def _up(v: torch.Tensor) -> torch.Tensor:
    f = v.float()
    inf = torch.full_like(f, float("inf"))
    return torch.where(f.double() < v, torch.nextafter(f, inf), f)


def build_proxy(w: torch.Tensor, chunk: int = 4096, *, out=None, noise=None):
    """INT4 codes and BF16 scales in lane order, FP32 radius pairs of BF16 `w`.

    codes [V / 64, K / 32, 64, 4] int32: eight signed nibbles in column order.
    scales [V / 64, K / 128, 64, 4] BF16. radius [2, V].
    `noise` (tests) is a generator that replaces the codes with random ones.
    """
    v, k = w.shape
    if out is None:
        b, dev = v // ROWS, w.device
        out = (
            torch.empty(b, k // 32, ROWS, 4, dtype=torch.int32, device=dev),
            torch.empty(b, k // 128, ROWS, 4, dtype=torch.bfloat16, device=dev),
            torch.empty(2, v, dtype=torch.float32, device=dev),
        )
    codes, scales, radius = out
    shift = torch.arange(0, 32, 4, device=w.device)
    for r0 in range(0, v, chunk):
        rows = w[r0 : r0 + chunk]
        mag = rows.view(torch.int16) & 0x7FFF
        # Same envelope as the gfx1151 head: no overflow, no flushed products.
        if ((mag > (167 << 7)) | ((mag != 0) & (mag < (87 << 7)))).any():
            raise ValueError("head outside the finite BF16 certification envelope")
        wr = rows.float()
        n = wr.shape[0]
        grp = wr.view(n, k // 32, 32)
        s = (grp.abs().amax(-1) / 7).bfloat16()
        sf = s.float().unsqueeze(-1)
        q = (grp / torch.where(sf > 0, sf, 1)).round().clamp(-7, 7)
        if noise is not None:
            q = torch.randint_like(q, -7, 8, generator=noise)
        p = (q * sf).view(n, k).double()
        nib = (q.view(n, k // 32, 4, 8).to(torch.int64) & 15) << shift
        word = nib.sum(-1)
        word = torch.where(word >= 1 << 31, word - (1 << 32), word).to(torch.int32)
        b = slice(r0 // ROWS, (r0 + n) // ROWS)
        codes[b] = word.view(-1, ROWS, k // 32, 4).transpose(1, 2)
        scales[b] = s.view(-1, ROWS, k // 128, 4).transpose(1, 2)
        wd = wr.double()
        norm = torch.linalg.vector_norm
        pn = norm(p, dim=-1)
        f = norm(wd - p, dim=-1) + _gamma(k + 8) * norm(wd, dim=-1) + _gamma(160) * pn
        h = (1 + _gamma(160)) * pn
        pair = torch.stack((f, h)) * (1 + 2.0**-30)
        pair = torch.where(pair > 0, pair.clamp_min(2.0**-126), pair)
        radius[:, r0 : r0 + n] = _up(pair)
    return codes, scales, radius


@triton.jit
def _proxy(X, Codes, Scales, A, Best, V, M: tl.constexpr, K: tl.constexpr):
    """Proxy scores of 64 rows. The query stays exact, so no digits are needed."""
    block = tl.program_id(0)
    r = tl.arange(0, 64)
    q = tl.arange(0, 16)
    live = (q < M)[:, None]
    codes = Codes + block.to(tl.int64) * (2 * K * 4)
    scales = Scales + block.to(tl.int64) * (2 * K)
    acc = tl.zeros((16, 64), tl.float32)
    sh = (28 - 4 * tl.arange(0, 8))[None, None, :]
    for g in range(K // 32):
        word = tl.load(codes + g * 256 + r[:, None] * 4 + tl.arange(0, 4)[None, :])
        p = ((word[:, :, None] << sh) >> 28).to(tl.float32).to(tl.bfloat16)
        x = tl.load(
            X + q[:, None] * K + g * 32 + tl.arange(0, 32)[None, :], live, other=0.0
        )
        part = tl.dot(x, tl.trans(tl.reshape(p, (64, 32))), out_dtype=tl.float32)
        sw = tl.load(scales + g // 4 * 256 + r * 4 + g % 4).to(tl.float32)
        acc += part * sw[None, :]
    row = block * 64 + r
    tl.store(A + q[:, None] * V + row[None, :], acc, live)
    # Order keys, not values: a NaN must not break the index.
    top = tl.where(acc == acc, acc, float("-inf"))
    val, idx = tl.max(top, axis=1, return_indices=True)
    tl.store(Best + (q * (V // 64) + block) * 2, val, q < M)
    tl.store(
        Best + (q * (V // 64) + block) * 2 + 1, (block * 64 + idx).to(tl.float32), q < M
    )


@triton.jit
def _chain(X, W, rows, M: tl.constexpr, K: tl.constexpr):
    """[16, 16] scores of 16 rows of one 256-row tile, in the order of torch.mm."""
    q = tl.arange(0, 16)
    ks = tl.arange(0, 128)
    start = (tl.max(rows, axis=0) >> 8) & 15
    acc = tl.zeros((16, 16), tl.float32)
    for s in range(K // 128):
        c = start + s
        c = tl.where(c >= K // 128, c - K // 128, c) * 128
        x = tl.load(X + q[:, None] * K + c + ks[None, :], (q < M)[:, None], other=0.0)
        w = tl.load(W + rows[None, :].to(tl.int64) * K + c + ks[:, None])
        acc = tl.dot(x, w, acc=acc)
    return acc


@triton.jit
def _seed(
    X, W, Best, Valid, Mask, Ctl, Count, V: tl.constexpr, M: tl.constexpr,
    K: tl.constexpr,
):  # fmt: skip
    m = tl.program_id(0)
    N: tl.constexpr = V // 64
    i = tl.arange(0, N)
    val = tl.load(Best + (m * N + i) * 2)
    at = tl.argmax(val, axis=0)
    row = tl.load(Best + (m * N + at) * 2 + 1).to(tl.int32)
    score = _chain(X, W, row + tl.zeros([16], tl.int32), M, K)
    pick = (tl.arange(0, 16)[:, None] == m) & (tl.arange(0, 16)[None, :] == 0)
    thr = tl.sum(tl.sum(tl.where(pick, score, 0.0), axis=1), axis=0)
    ss = tl.zeros([1024], tl.float32)
    for c in tl.static_range(K // 1024):
        x = tl.load(X + m * K + c * 1024 + tl.arange(0, 1024)).to(tl.float32)
        ss += x * x
    xn = tl.sqrt(tl.sum(ss)) * (1.0 + 2.0**-9)
    ok = (xn >= 2.0**-24) & (xn <= 2.0**48) & (tl.abs(thr) < float("inf"))
    ok = ok & (tl.load(Valid) != 0)
    # A grammar may forbid the seed. Then its score bounds nothing.
    word = tl.load(Mask + m * (V // 32) + row // 32)
    ok = ok & (((word >> (row % 32)) & 1) != 0)
    tl.store(Ctl + m * 4, tl.where(ok, thr, float("-inf")))
    tl.store(Ctl + m * 4 + 1, tl.where(ok, xn, 0.0))
    tl.store(Ctl + m * 4 + 2, 0.0)
    tl.store(Ctl + m * 4 + 3, 0.0)
    if m == 0:
        tl.store(Count + tl.arange(0, 16), 0)


@triton.jit
def _filter(A, Radius, Ctl, Peer, Count, List, Out, V, M: tl.constexpr):
    block = tl.program_id(0)
    lane = tl.arange(0, 64)
    row = block * 64 + lane
    f = tl.load(Radius + row)
    h = tl.load(Radius + V + row)
    lose = tl.full([64], True, tl.int1)
    for m in tl.static_range(M):
        hi = tl.load(A + m * V + row)
        hi += tl.load(Ctl + m * 4 + 1) * f + tl.load(Ctl + m * 4 + 2) * h
        hi += tl.abs(hi) * 2.0**-20 + 1e-37
        thr = tl.load(Ctl + m * 4)
        if Peer is not None:
            both = tl.maximum(thr, tl.load(Peer + m * 4))
            thr = tl.where(tl.load(Ctl + m * 4 + 1) > 0, both, thr)
        lose = lose & (hi < thr)
    for m in tl.static_range(M):
        tl.store(Out + m * V + row, tl.full([64], float("-inf"), tl.float32))
    keep = (~lose).to(tl.int32)
    n = tl.sum(keep, axis=0)
    if n > 0:
        cls = (block >> 2) & 15
        before = tl.where(lane[None, :] < lane[:, None], keep[None, :], 0)
        at = cls * (V // 16) + tl.atomic_add(Count + cls, n) + tl.sum(before, axis=1)
        tl.store(List + at, row, keep != 0)


@triton.jit
def _rescore(X, W, Count, List, Out, V, M: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    cls = pid % 16
    count = tl.load(Count + cls)
    mine = List + cls * (V // 16)
    i = tl.arange(0, 16)
    for at in range(pid // 16 * 16, count, tl.num_programs(0)):
        # A short batch repeats its first row.
        rows = tl.load(mine + tl.where(at + i < count, at + i, at))
        score = _chain(X, W, rows, M, K)
        tl.store(Out + i[:, None] * V + rows[None, :], score, i[:, None] < M)


@triton.jit
def _top(Out, Mask, Top, first, V: tl.constexpr, PARTS: tl.constexpr):
    """Score and token ID of the best allowed row in each of PARTS runs of rows."""
    m, part = tl.program_id(0), tl.program_id(1)
    N: tl.constexpr = V // PARTS
    row = part * N + tl.arange(0, N)
    word = tl.load(Mask + m * (V // 32) + part * (N // 32) + tl.arange(0, N // 32))
    bit = (word[:, None] >> tl.arange(0, 32)[None, :]) & 1
    val = tl.load(Out + m * V + row)
    val = tl.where((val == val) & (tl.reshape(bit, (N,)) != 0), val, float("-inf"))
    at = Top + (m * PARTS + part) * 2
    tl.store(at, tl.max(val, axis=0))
    tl.store(at + 1, (first + part * N + tl.argmax(val, axis=0)).to(tl.float32))


@triton.jit
def _merge(Tops, Out, V, M: tl.constexpr, PARTS: tl.constexpr, N: tl.constexpr):
    """Logits of the whole vocabulary: the best row of both ranks, -inf elsewhere."""
    m, run = tl.program_id(0), tl.program_id(1)
    part = tl.arange(0, PARTS)[None, :] + (tl.arange(0, 2)[:, None] * M + m) * PARTS
    at = Tops + tl.reshape(part, (2 * PARTS,)) * 2
    val = tl.load(at)
    best = tl.argmax(val, axis=0)
    won = tl.load(Tops + (best // PARTS * M + m) * PARTS * 2 + best % PARTS * 2 + 1)
    row = run * N + tl.arange(0, N)
    out = tl.where(row == won.to(tl.int32), tl.max(val, axis=0), float("-inf"))
    tl.store(Out + m * V + row, out)


def merge(scores, mask, rank, out):
    """Logits [m, 2 v] with the best allowed row of both ranks' `scores` [m, v]."""
    m, v = scores.shape
    top = scores.new_empty((m, 64, 2))
    _top[(m, 64)](scores, mask, top, rank * v, v, 64)
    tops = tensor_model_parallel_all_gather(top, dim=0)
    _merge[(m, 2 * v // 1024)](tops, out, 2 * v, m, 64, 1024)


def certified_logits(x, w, codes, scales, radius, valid, mask, out=None, rank=None):
    m, V = len(x), len(w)
    blocks = V // ROWS
    a = x.new_empty((m, V), dtype=torch.float32)
    best = x.new_empty((m, blocks, 2), dtype=torch.float32)
    ctl = x.new_empty((m, 4), dtype=torch.float32)
    out = x.new_empty((m, V), dtype=torch.float32) if out is None else out
    count = x.new_empty(16, dtype=torch.int32)
    listed = x.new_empty(V, dtype=torch.int32)
    _proxy[(blocks,)](x, codes, scales, a, best, V, m, K, num_warps=1)
    _seed[(m,)](x, w, best, valid, mask, ctl, count, V, m, K, num_warps=1)
    peer = None
    if rank is not None:
        peer = tensor_model_parallel_all_gather(ctl, dim=0)[(1 - rank) * m :]
    _filter[(blocks,)](a, radius, ctl, peer, count, listed, out, V, m, num_warps=1)
    _rescore[(1024,)](x, w, count, listed, out, V, m, K, num_warps=1)
    return out, ctl


class CertifiedHead:
    """Greedy FP32 logits of the released head for one to four rows.

    Every row that can still be the maximum has its deployed score. The others
    are -inf. `ready` is the host view and `valid` the device view of whether
    the proxy matches the weight. Kernels read `valid`, so a failed reload
    turns later calls into the full head.

    The head runs outside the target graph. Small CUDA graphs keep the host
    cost of its launches to a single replay.

    A grammar has one bit per token and row. The runner masks the logits later.
    A dropped row scores below an allowed row, so the masked argmax is
    unchanged. If the grammar forbids the best proxy row, every row is kept.
    The seed kernel reads one word per row straight from pinned host memory,
    so there is one graph per row count and mask slot.

    `rank` is this rank of two, or None for the whole head. Its graphs hold
    collectives, so the ranks load, fail and replay together.
    """

    def __init__(self, w: torch.Tensor, backend: str = "flydsl", rank=None):
        self.backend, self.rank = backend, rank
        v = len(w)
        self.words = slice((rank or 0) * v // 32, ((rank or 0) + 1) * v // 32)
        self.valid = torch.zeros(1, dtype=torch.int32, device=w.device)
        self.proxy: tuple[torch.Tensor, ...] = ()
        self.graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self.rows = torch.zeros(4, K, dtype=w.dtype, device=w.device)
        self.out = torch.empty(4, V, dtype=torch.float32, device=w.device)
        self.address = w.data_ptr()  # captured by the graphs
        self.mask = torch.full((4, v // 32), -1, dtype=torch.int32, device=w.device)
        self.slots = [UvaBuffer((4, v // 32), torch.int32) for _ in range(SLOTS)]
        self.turn = 0
        self.refresh(w)

    def refresh(self, w: torch.Tensor) -> None:
        self.ready = False
        self.valid.zero_()
        fault = None
        try:
            self.proxy = build_proxy(w, out=self.proxy or None)
        except (ValueError, RuntimeError) as e:
            # Out of memory on one rank must not leave the other one waiting.
            fault = ValueError(f"no proxy: {e}")
            fault.__cause__ = e
        self._agree(fault)
        self._arm(w)

    def _agree(self, fault: ValueError | None) -> None:
        """Raise on every rank when one has a fault."""
        if self.rank is not None:
            good = torch.full((4,), float(fault is None), device=self.valid.device)
            if not tensor_model_parallel_all_gather(good).all():
                fault = fault or ValueError("the other rank has no certified head")
        if fault is not None:
            raise fault

    def _arm(self, w: torch.Tensor) -> None:
        """Compile and capture every width once the full mode equals torch.mm."""
        if w.data_ptr() != self.address:
            self.graphs.clear()
            self.address = w.data_ptr()
        gen = torch.Generator(w.device).manual_seed(0)
        x = torch.randn(4, K, device=w.device, generator=gen).to(w.dtype)
        fault = None
        for m in range(1, 5):
            full = torch.mm(x[:m], w.t(), out_dtype=torch.float32)
            mine = self(x[:m], w)
            if not torch.equal(mine.view(torch.int32), full.view(torch.int32)):
                fault = ValueError(f"the BF16 head GEMM changed its K order at M={m}")
        self._agree(fault)
        if not self.graphs:
            # Outside the engine's capture, AITER gathers through its registered pool.
            masks = [buf.uva() for buf in self.slots] + [self.mask]
            for (slot, mask), m in product(enumerate(masks), range(1, 5)):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    self.logits(self.rows[:m], w, mask, self.out[:m])
                self.graphs[m, slot] = graph
        self.valid.fill_(1)
        self.ready = True

    def __call__(self, x, w, mask=None, out=None) -> torch.Tensor:
        """Scores of the rows in `w`."""
        mask = self.mask if mask is None else mask
        args = x, w, *self.proxy, self.valid, mask, out, self.rank
        if self.backend == "triton":
            return certified_logits(*args)[0]
        from . import gfx950_certified_head_fly

        return gfx950_certified_head_fly.certified_logits(*args)[0]

    def logits(self, x, w, mask, out) -> None:
        """Logits `out` of the whole vocabulary."""
        if self.rank is None:
            self(x, w, mask, out)
            return
        scores = self(x, w, mask)
        if self.backend == "triton":
            merge(scores, mask, self.rank, out)
            return
        from . import gfx950_certified_head_fly

        gfx950_certified_head_fly.merge(scores, mask, self.rank, out)

    def replay(
        self,
        hidden_states: torch.Tensor,
        rows: torch.Tensor,
        grammar: np.ndarray | None = None,
    ) -> torch.Tensor:
        """Logits of hidden_states[rows]. The next replay overwrites them."""
        m, slot = rows.numel(), SLOTS
        if grammar is not None:
            self.turn = slot = (self.turn + 1) % SLOTS
            self.slots[slot].np[:m] = grammar[:m, self.words]
        logger.info_once(
            "Certified head serves M=%d, grammar=%s", m, grammar is not None
        )
        torch.index_select(hidden_states, 0, rows, out=self.rows[:m])
        self.graphs[m, slot].replay()
        return self.out[:m]


def register(model) -> None:
    """Build or refresh `model.certified_head` after the target head is loaded."""
    mode = envs.VLLM_ROCM_ML5_GFX950_CERTIFIED_HEAD
    layer = model.lm_head
    w = getattr(layer, "weight", None)
    if (
        mode == "off"
        or not GFX950
        or type(layer) is not ParallelLMHead
        or not isinstance(
            layer.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
        )
        or not plain_projection(model.logits_processor, layer)
        or w is None
        or w.shape != (V // layer.tp_size, K)
        or w.dtype != torch.bfloat16
        or not w.is_contiguous()
        or not w.is_cuda
    ):
        return
    head = getattr(model, "certified_head", None)
    try:
        if head is None:
            rank = layer.tp_rank if layer.tp_size > 1 else None
            model.certified_head = head = CertifiedHead(w.data, mode, rank)
        else:
            head.refresh(w.data)
    except (ValueError, RuntimeError) as e:
        # The ranks agree on a ValueError. Another error may be on this rank alone.
        if layer.tp_size > 1 and not isinstance(e, ValueError):
            raise
        logger.warning("Certified head unavailable, using the full head", exc_info=True)
        return
    logger.info(
        "gfx950 certified head (%s): INT4 proxy %.1f MiB for %s",
        mode,
        sum(t.nbytes for t in head.proxy) / 2**20,
        tuple(w.shape),
    )


def plain_projection(processor, head) -> bool:
    return (
        type(processor) is LogitsProcessor
        and getattr(head, "bias", None) is None
        and head.tp_size <= (2 if envs.VLLM_ROCM_ML5_TP2_ASSIST else 1)
        and processor.head_dtype == torch.float32
        and not processor.logits_as_input
        and processor.org_vocab_size == processor.vocab_size == V
        and processor.soft_cap is None
        and processor.scale == 1.0
    )


def eligible(slots, temperatures, processing, prompt_logprobs) -> bool:
    """Every active slot is greedy, unprocessed and without prompt logprobs."""
    return (
        slots.size > 0
        and bool(np.all(temperatures[slots] == 0.0))
        and not np.any(processing[slots])
        and not np.any(prompt_logprobs[slots])
    )


def grammar_bits(runner, batch, output) -> np.ndarray | None:
    """Mask rows that match the logit rows of a single request, else None."""
    worker, bits = runner.structured_outputs_worker, output.grammar_bitmask
    if (
        worker is None
        or len(batch.req_ids) != 1
        or list(output.structured_output_request_ids) != list(batch.req_ids)
        or not 0 < batch.logits_indices.numel() <= worker.mask_stride
        or bits.shape != (worker.mask_stride, V // 32)
        or bits.dtype != np.int32
    ):
        return None
    return bits


def try_sample_logits(runner, batch, grammar_output, hidden_states):
    """Certified logits of this verify step, or None when the full head must run."""
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    model = runner.model
    model = getattr(model, "language_model", model)
    head = getattr(model, "certified_head", None)
    if head is None or not head.ready:
        return None
    if model.lm_head.weight.data_ptr() != head.address:
        return None
    m = batch.logits_indices.numel()
    sampler, worker = runner.sampler, runner.prompt_logprobs_worker
    spec, slots = runner.speculative_config, batch.idx_mapping_np
    if (
        not 0 < m <= 4
        or hidden_states.ndim != 2
        or hidden_states.dtype != torch.bfloat16
        or type(sampler) is not Sampler
        or worker is None
        or sampler.return_sampling_mask
        or sampler.trace_replay_state is not None
        or sampler.get_logprobs_dims(slots) is not None
        or runner.lora_config is not None
        or runner.batch_sharder is not None
        or runner.masked_token_ids is not None
        or (batch.has_structured_output_reqs and grammar_output is None)
        or not worker.token_id_scores.keys().isdisjoint(batch.req_ids)
        or type(runner.rejection_sampler) not in (type(None), RejectionSampler)
        or (spec is not None and spec.rejection_sample_method not in METHODS)
        or (spec is not None and spec.enable_adaptive_verification)
        or not eligible(
            slots,
            sampler.sampling_states.temperature.np,
            sampler.needs_logits_processing,
            worker.uses_prompt_logprobs,
        )
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    bits = None
    if grammar_output is not None:
        bits = grammar_bits(runner, batch, grammar_output)
        if bits is None:
            return None
    return head.replay(hidden_states, batch.logits_indices, bits)
