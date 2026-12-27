# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1151 certified greedy head over BF16 or decoded MX8 rows (experimental).

For BF16 head row w, proxy p and query x, the two FP32 reductions differ by
at most ||x|| (||w-p|| + gamma(16)||w|| + gamma(K+1)||p||) in the normal
range. This follows from the dot product error bound and Cauchy-Schwarz.
The packed reduction uses three pairwise levels, three chunks, five lane
adds and two wave adds. A rescored seed gives a lower bound on the maximum.
Only a strict loss can be pruned, so equal scores retain lowest-ID argmax.

For the released Strix head at M <= 4:

1. `_proxy_gemv`: INT4 proxy scores a = x . p (FP32, any order).
2. torch argmax picks one seed row per query; the packed GEMV rescores it
   exactly, which gives a lower bound T on that query's maximum.
3. `_select`: rows with a + R >= T for any query go to `ids` (atomic count).
4. The packed GEMV in its selected mode rescores `ids[:count]` with the
   released head's per-row arithmetic; `_scatter` writes them into -inf logits.
5. If count exceeds the capacity, or an input is not finite, ctl[1] is set and
   the guarded packed GEMV recomputes every row. For a single grammar request,
   the seed must also survive the exact mask applied later by the runner.
   Otherwise the threshold is invalid for the allowed set and we fall back.

Proxy codes are q + 8 in sequential nibbles (byte j: column 2j low, 2j + 1
high), with a BF16 scale per 32 columns.
"""

import logging

import numpy as np
import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.layers.lossless_pack.format import PackedWeight
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

U = 2.0**-24
# Roundings on one reduction path of the gfx1151 packed head GEMV.
EXACT_ROUNDINGS = 16


def _gamma(n: int) -> float:
    return n * U / (1 - n * U)


@triton.jit
def _proxy_gemv(
    x_ptr, codes_ptr, scales_ptr, out_ptr, V,
    M: tl.constexpr, K: tl.constexpr, BN: tl.constexpr,
):  # fmt: skip
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    rmask = rows < V
    cols = tl.arange(0, 128)
    rows64 = rows.to(tl.int64)
    # Elementwise accumulators; one cross-lane reduction at the end.
    acc0 = tl.zeros([BN, 128], tl.float32)
    acc1 = tl.zeros([BN, 128], tl.float32)
    acc2 = tl.zeros([BN, 128], tl.float32)
    acc3 = tl.zeros([BN, 128], tl.float32)
    for c in tl.static_range(K // 256):
        b = tl.load(
            codes_ptr + rows64[:, None] * (K // 2) + c * 128 + cols[None, :],
            mask=rmask[:, None],
            other=136,
        ).to(tl.int32)
        sc = tl.load(
            scales_ptr + rows64[:, None] * (K // 32) + c * 8 + cols[None, :] // 16,
            mask=rmask[:, None],
            other=0.0,
        ).to(tl.float32)
        w_lo = ((b & 15) - 8).to(tl.float32) * sc
        w_hi = ((b >> 4) - 8).to(tl.float32) * sc
        xo = c * 256 + 2 * cols
        x = tl.load(x_ptr + xo).to(tl.float32)
        xh = tl.load(x_ptr + xo + 1).to(tl.float32)
        acc0 += w_lo * x[None, :] + w_hi * xh[None, :]
        if M > 1:
            x = tl.load(x_ptr + K + xo).to(tl.float32)
            xh = tl.load(x_ptr + K + xo + 1).to(tl.float32)
            acc1 += w_lo * x[None, :] + w_hi * xh[None, :]
        if M > 2:
            x = tl.load(x_ptr + 2 * K + xo).to(tl.float32)
            xh = tl.load(x_ptr + 2 * K + xo + 1).to(tl.float32)
            acc2 += w_lo * x[None, :] + w_hi * xh[None, :]
        if M > 3:
            x = tl.load(x_ptr + 3 * K + xo).to(tl.float32)
            xh = tl.load(x_ptr + 3 * K + xo + 1).to(tl.float32)
            acc3 += w_lo * x[None, :] + w_hi * xh[None, :]
    tl.store(out_ptr + rows, tl.sum(acc0, axis=1), mask=rmask)
    if M > 1:
        tl.store(out_ptr + V + rows, tl.sum(acc1, axis=1), mask=rmask)
    if M > 2:
        tl.store(out_ptr + 2 * V + rows, tl.sum(acc2, axis=1), mask=rmask)
    if M > 3:
        tl.store(out_ptr + 3 * V + rows, tl.sum(acc3, axis=1), mask=rmask)


@triton.jit
def _norms(
    x_ptr, seed_scores_ptr, xn_ptr, thr_ptr, flag_ptr, seed_ids_ptr, mask_ptr,
    M: tl.constexpr, K: tl.constexpr,
):  # fmt: skip
    m = tl.program_id(0)
    ss = tl.zeros([1024], tl.float32)
    for c in tl.static_range(K // 1024):
        x = tl.load(x_ptr + m * K + c * 1024 + tl.arange(0, 1024)).to(tl.float32)
        ss += x * x
    # Inflate past the FP32 sum and sqrt roundings (relative error < K * 2^-24).
    xn = tl.sqrt(tl.sum(ss)) * (1.0 + 2.0**-9)
    thr = tl.load(seed_scores_ptr + m * M + m)
    # Avoid a vanishing radius if the FP32 squares underflow.
    ok = (xn >= 2.0**-24) & (xn <= 2.0**48) & (tl.abs(thr) < float("inf"))
    flag = tl.load(flag_ptr)
    ok = ok & (flag != 0)
    if mask_ptr is not None:
        # The single request owns bitmask row m. Bit 1 means allowed.
        token = tl.load(seed_ids_ptr + m)
        word = tl.load(mask_ptr + m * 8192 + token // 32)
        ok = ok & (((word >> (token % 32)) & 1) != 0)
    tl.store(xn_ptr + m, tl.where(ok, xn, 0.0))
    # A failed query keeps every row, which overflows into the full head.
    tl.store(thr_ptr + m, tl.where(ok, thr, float("-inf")))


@triton.jit
def _select(
    a_ptr, rad_ptr, xn_ptr, thr_ptr, ids_ptr, ctl_ptr, V, CAP,
    M: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rmask = rows < V
    rad = tl.load(rad_ptr + rows, mask=rmask, other=0.0)
    keep = tl.zeros([BLOCK], tl.int1)
    for m in tl.static_range(M):
        a = tl.load(a_ptr + m * V + rows, mask=rmask, other=0.0)
        hi = a + rad * tl.load(xn_ptr + m)
        # Norm inflation covers the product. Round the sum outward as well.
        hi = hi + tl.abs(hi) * 2.0**-22 + 1e-37
        keep = keep | (hi >= tl.load(thr_ptr + m)) | (hi != hi)
    keep = keep & rmask
    n = tl.sum(keep.to(tl.int32))
    base = tl.atomic_add(ctl_ptr, n)
    pos = base + tl.cumsum(keep.to(tl.int32), 0) - 1
    tl.store(ids_ptr + pos, rows, mask=keep & (pos < CAP))


@triton.jit
def _finish(ctl_ptr, CAP):
    count = tl.load(ctl_ptr)
    tl.store(ctl_ptr + 1, (count > CAP).to(tl.int32))
    tl.store(ctl_ptr, tl.where(count > CAP, 0, count))


@triton.jit
def _scatter(
    scores_ptr, ids_ptr, ctl_ptr, out_ptr, V, CAP,
    M: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = j < tl.load(ctl_ptr)
    rows = tl.load(ids_ptr + j, mask=live, other=0)
    for m in tl.static_range(M):
        s = tl.load(scores_ptr + m * CAP + j, mask=live, other=0.0)
        tl.store(out_ptr + m * V + rows, s, mask=live)
        # Defense in depth. A nonfinite selected score invalidates all rows.
        bad = tl.sum((live & ~(tl.abs(s) < float("inf"))).to(tl.int32), 0)
        if bad != 0:
            tl.atomic_or(ctl_ptr + 1, 1)


def build_proxy(w: torch.Tensor, chunk_rows: int = 1024, *, out=None):
    """INT4 codes, BF16 scales and FP32 radius factors for BF16 head `w` [V, K]."""
    v, k = w.shape
    if out is None:
        codes = torch.empty(v, k // 2, dtype=torch.uint8, device=w.device)
        scales = torch.empty(v, k // 32, dtype=torch.bfloat16, device=w.device)
        radius = torch.empty(v, dtype=torch.float32, device=w.device)
    else:
        codes, scales, radius = out
    for r0 in range(0, v, chunk_rows):
        rows = w[r0 : r0 + chunk_rows]
        # Inspect BF16 bits before any conversion that could flush denormals.
        # With K=3072, |w|<=2^40 and ||x||<=2^48, even a sum of
        # absolute products is <2^102. The lower limits on nonzero weights
        # and query norm give >2^-96 slack from norm inflation alone.
        # This covers 3072 flushed FP32 products/reductions (<2^-110);
        # a flushed BF16 input contributes <=2^-126 * ||w||_1.
        mag = rows.view(torch.int16) & 0x7FFF
        if ((mag > (167 << 7)) | ((mag != 0) & (mag < (87 << 7)))).any():
            raise ValueError("head outside the finite BF16 certification envelope")
        wr = rows.float()
        n = wr.shape[0]
        grp = wr.view(n, k // 32, 32)
        s = (grp.abs().amax(-1) / 7).bfloat16()
        sf = s.float().unsqueeze(-1)
        q = (grp / torch.where(sf > 0, sf, 1)).round().clamp(-7, 7)
        p = (q * sf).view(n, k)
        q = q.view(n, k // 2, 2).to(torch.int32) + 8
        codes[r0 : r0 + n] = (q[..., 0] | (q[..., 1] << 4)).to(torch.uint8)
        scales[r0 : r0 + n] = s
        wd, pd = wr.double(), p.double()
        f = (
            torch.linalg.vector_norm(wd - pd, dim=-1)
            + _gamma(EXACT_ROUNDINGS) * torch.linalg.vector_norm(wd, dim=-1)
            + _gamma(k + 1) * torch.linalg.vector_norm(pd, dim=-1)
        ) * (1 + 2.0**-30)
        # Preserve zero for exact zero rows and never store a positive
        # subnormal radius, even on a device configured to flush them.
        f = torch.where(f > 0, f.clamp_min(2.0**-126), f)
        f32 = f.float()
        radius[r0 : r0 + n] = torch.where(
            f32.double() < f,
            torch.nextafter(f32, torch.full_like(f32, float("inf"))),
            f32,
        )
    return codes, scales, radius


class StrixCertifiedHead:
    """Greedy logits for M <= 4: exact on every candidate, -inf elsewhere."""

    slice_rows = 16384

    def __init__(
        self,
        w: torch.Tensor,
        packed: PackedWeight | None,
        capacity: int = 4096,
        proxy: str = "flydsl",
    ):
        self.v, self.k = w.shape
        self.packed = packed
        self.capacity = capacity
        self.proxy = proxy
        self.valid = torch.zeros(1, dtype=torch.int32, device=w.device)
        self.ready = False
        self.codes = torch.empty(
            self.v, self.k // 2, dtype=torch.uint8, device=w.device
        )
        self.scales = torch.empty(
            self.v, self.k // 32, dtype=torch.bfloat16, device=w.device
        )
        self.radius = torch.empty(self.v, dtype=torch.float32, device=w.device)
        self.refresh(w, packed)

    def invalidate(self):
        # Existing graph replays read this address, including after a failed reload.
        self.ready = False
        self.valid.zero_()

    def _rows(self, w, rows):
        return w[rows]

    def refresh(self, w: torch.Tensor, packed: PackedWeight | None) -> None:
        self.invalidate()
        self.packed = packed
        # No reduction scratch survives a slice. On Strix the caching allocator
        # otherwise retains several GiB of temporaries until the end of loading.
        for start in range(0, self.v, self.slice_rows):
            rows = slice(start, start + self.slice_rows)
            build_proxy(
                self._rows(w, rows),
                out=(self.codes[rows], self.scales[rows], self.radius[rows]),
            )
            if w.is_cuda and (
                (start + self.slice_rows) % 16384 == 0
                or start + self.slice_rows >= self.v
            ):
                torch.accelerator.empty_cache()
        if w.is_cuda:
            self._warmup_norms()
        self.valid.fill_(1)
        self.ready = True

    def _warmup_norms(self) -> None:
        # A batch can drain to a single grammar request after serving warmup.
        # Triton specializes on both M and whether mask_ptr is None. Compile
        # every eligible verify width before marking either head type ready.
        x = self.valid.new_empty((4, self.k), dtype=torch.bfloat16)
        seed = self.valid.new_empty((4, 4), dtype=torch.float32)
        xn, thr = seed.new_empty(4), seed.new_empty(4)
        ids = self.valid.new_empty(4)
        mask = self.valid.new_empty((4, 8192))
        for m in range(1, 5):
            for grammar in (None, mask):
                _norms.warmup(
                    x, seed, xn, thr, self.valid, ids, grammar, M=m, K=self.k, grid=(m,)
                )

    def _gemv(self, sel: int, n: int, x: torch.Tensor, y: torch.Tensor, ids, ctl):
        from vllm.model_executor.layers.lossless_pack.gemv import build_selected_head

        m = x.shape[0]
        pw = self.packed
        assert pw is not None
        build_selected_head(m, n, self.k, sel)(
            x.contiguous().view(-1).view(torch.int32),
            pw.p0.view(-1).view(torch.int32),
            pw.e.view(-1).view(torch.int32),
            pw.esc.view(-1).view(torch.int32),
            y.view(-1),
            ids,
            ctl,
            torch.cuda.current_stream(),
        )

    def __call__(self, x: torch.Tensor, *, grammar=None, trace=None) -> torch.Tensor:
        m, v, cap = x.shape[0], self.v, self.capacity
        assert 0 < m <= 4 and x.dtype == torch.bfloat16
        x = x.contiguous()
        # Scratch belongs to this invocation (or its captured graph). Only
        # immutable model data and reload validity are shared between streams.
        dev = x.device
        ids = torch.zeros(cap, dtype=torch.int32, device=dev)
        ctl = torch.zeros(2, dtype=torch.int32, device=dev)
        seed_ctl = torch.zeros(2, dtype=torch.int32, device=dev)
        xn = torch.empty(m, dtype=torch.float32, device=dev)
        thr = torch.empty_like(xn)
        a = torch.zeros(m, v, dtype=torch.float32, device=x.device)
        if self.proxy == "flydsl":
            from vllm.model_executor.layers.lossless_pack.gemv import (
                build_int4_proxy_gemv,
            )

            build_int4_proxy_gemv(m, v, self.k)(
                x.view(-1).view(torch.int32),
                self.codes.view(-1).view(torch.int32),
                self.scales.view(-1).view(torch.int16),
                a.view(-1),
                self.valid,
                torch.cuda.current_stream(),
            )
        else:
            bn, warps = (16, 8) if m in (1, 4) else (8, 2)
            _proxy_gemv[(triton.cdiv(v, bn),)](
                x, self.codes, self.scales, a, v, M=m, K=self.k, BN=bn, num_warps=warps
            )
        seed_ids = a.argmax(-1).to(torch.int32)
        seed = torch.empty(m, m, dtype=torch.float32, device=x.device)
        seed_ctl[:1].fill_(m)
        self._gemv(1, m, x, seed, seed_ids, seed_ctl)
        _norms[(m,)](
            x, seed, xn, thr, self.valid, seed_ids, grammar,
            M=m, K=self.k,
        )  # fmt: skip
        _select[(triton.cdiv(v, 1024),)](
            a, self.radius, xn, thr, ids, ctl, v, cap,
            M=m, BLOCK=1024,
        )  # fmt: skip
        _finish[(1,)](ctl, cap)
        scores = torch.empty(m, cap, dtype=torch.float32, device=x.device)
        self._gemv(1, cap, x, scores, ids, ctl)
        out = torch.full((m, v), float("-inf"), device=x.device, dtype=torch.float32)
        _scatter[(triton.cdiv(cap, 256),)](
            scores, ids, ctl, out, v, cap, M=m, BLOCK=256
        )
        self._gemv(2, v, x, out, ids, ctl)
        if trace is not None:
            trace.update(ctl=ctl, seed_ids=seed_ids)
        # Opt-in parity diagnostics only. Never sync during graph capture.
        if (
            logger.isEnabledFor(logging.DEBUG)
            and not torch.cuda.is_current_stream_capturing()
        ):
            count, fallback = ctl.tolist()
            logger.debug(
                "Certified head launch M=%d proxy=%s kept=%d fallback=%d",
                m,
                self.proxy,
                count,
                fallback,
            )
        return out


class StrixCertifiedMX8Head(StrixCertifiedHead):
    """The same certificate over the packed MXFP8 target head: the proxy is
    built from the dequantized MX8 rows, survivors and the fallback use the
    deployed gfx1151 MX8 GEMV arithmetic."""

    # Keep MX8 scale checks and dequantization to a single reduction tile.
    slice_rows = 1024

    def __init__(
        self,
        q: torch.Tensor,
        scales: torch.Tensor,
        capacity: int = 4096,
        proxy: str = "flydsl",
    ):
        self.q = q.view(torch.uint8)
        self.mx8_scales = scales
        super().__init__(q, None, capacity, proxy)

    def matches(self, layer):
        return (
            self.q.data_ptr() == layer.weight.data_ptr()
            and self.mx8_scales.data_ptr() == layer.weight_scale.data_ptr()
        )

    def _rows(self, w, rows):
        from vllm.model_executor.kernels.linear.mxfp8.rdna_mx8_exact import scales_exact
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            dequant_mxfp8_to_bf16,
        )

        if not scales_exact(w[rows], self.mx8_scales[rows]):
            raise ValueError("MX8 head outside exact BF16 decode range")
        return dequant_mxfp8_to_bf16(w[rows], self.mx8_scales[rows])

    def _gemv(self, sel: int, n: int, x: torch.Tensor, y: torch.Tensor, ids, ctl):
        from vllm.model_executor.kernels.linear.mxfp8.rdna_mx8_exact import (
            build_selected_head_1151,
        )

        build_selected_head_1151(x.shape[0], n, self.k, sel)(
            x.contiguous().view(-1).view(torch.int32),
            self.q.view(-1).view(torch.int32),
            self.mx8_scales.view(-1),
            y.view(-1),
            ids,
            ctl,
            torch.cuda.current_stream(),
        )


def register_mx8(layer):
    """Attach the optional proxy to the owner of both packed tensors."""
    q, scales = layer.weight, layer.weight_scale
    old = getattr(layer, "_certified_mx8", None)
    if old is not None:
        old.invalidate()
        layer._certified_mx8 = None
        if not old.matches(layer):
            old = None
    if q.shape != (262144, 3072) or not q.is_contiguous() or not scales.is_contiguous():
        return
    try:
        from vllm.utils.mem_utils import device_memory_info

        # Include the dequantized slice and the exact-scale check in scratch.
        if device_memory_info(q.device)[0] < (512 if old else 945) << 20:
            logger.warning("Insufficient memory for optional MX8 screening")
            return
        if old is None:
            head = StrixCertifiedMX8Head(q, scales)
        else:
            old.refresh(q, None)
            head = old
    except (ValueError, RuntimeError, MemoryError):
        logger.warning("MX8 screening unavailable; using full head", exc_info=True)
        return
    layer._certified_mx8 = head
    logger.info(
        "gfx1151 certified MX8 head: INT4 proxy %.1f MiB for %s",
        (head.codes.nbytes + head.scales.nbytes + head.radius.nbytes) / 2**20,
        tuple(q.shape),
    )


def register(w: torch.Tensor, packed: PackedWeight) -> StrixCertifiedHead:
    head = StrixCertifiedHead(w, packed)
    logger.info(
        "gfx1151 certified head: INT4 proxy %.1f MiB for %s",
        (head.codes.nbytes + head.scales.nbytes + head.radius.nbytes) / 2**20,
        tuple(w.shape),
    )
    return head


def optional_head(w, packed, free_bytes, previous=None):
    """Failure of optional screening must leave the exact pack usable."""
    if previous is not None:
        previous.invalidate()
    # Codes + scales + radii, plus 512 MiB for the measured 133 MiB
    # workspace and allocator overhead. The persistent copy exists on reload.
    v, k = w.shape
    need = 512 << 20
    if previous is None:
        need += v * (k // 2 + k // 16 + 4)
    if free_bytes < need:
        logger.warning("Insufficient memory for optional Strix screening")
        return None
    try:
        if previous is None:
            return register(w, packed)
        previous.refresh(w, packed)
        return previous
    except (ValueError, RuntimeError, MemoryError):
        logger.warning(
            "Strix screening unavailable; using exact packed head", exc_info=True
        )
        return None


def eligible(
    slots: np.ndarray,
    temperatures: np.ndarray,
    processing: np.ndarray,
    prompt_logprobs: np.ndarray,
    *,
    logprobs_dims: tuple[int, int] | None,
    prompt_scores: bool,
    masked: bool,
    replay: bool,
) -> bool:
    """Check only active slots, including every request in a mixed batch."""
    return (
        slots.size > 0
        and not (masked or replay or prompt_scores)
        and logprobs_dims is None
        and bool(np.all(temperatures[slots] == 0.0))
        and not np.any(processing[slots])
        and not np.any(prompt_logprobs[slots])
    )


def _single_grammar(runner, batch, output) -> np.ndarray | None:
    """Only position-for-position masks in the unsharded single-request case."""
    if output is None or runner.batch_sharder is not None:
        return None
    worker = runner.structured_outputs_worker
    bits = output.grammar_bitmask
    m = batch.logits_indices.numel()
    if (
        worker is None
        or len(batch.req_ids) != 1
        or output.structured_output_request_ids != batch.req_ids
        or not 0 < m <= 4
        or m > worker.mask_stride
        or bits.shape != (worker.mask_stride, 8192)
        or bits.dtype != np.int32
    ):
        return None
    return bits[:m]


def standard_verification(spec) -> bool:
    return spec is None or (
        spec.rejection_sample_method == "standard"
        and not spec.enable_adaptive_verification
    )


def plain_projection(processor, head, *, lora, embedding_bias=None) -> bool:
    return (
        lora is None
        and embedding_bias is None
        and getattr(head, "bias", None) is None
        and head.tp_size == 1
        and processor.head_dtype == torch.float32
        and not processor.logits_as_input
        and processor.org_vocab_size == processor.vocab_size == 262144
        and processor.soft_cap is None
        and processor.scale == 1.0
    )


def try_sample_logits(runner, batch, grammar_output, x):
    """Only the target sample call can request pruning. No ambient sampler flag."""
    m = live = x.shape[0]
    if envs.VLLM_ROCM_ML5_GFX1151_ADAPT_ROWS:
        from .adapt_rows import take_live_rows

        live = min(m, take_live_rows(runner.speculator))
    if not 0 < m <= 4 or x.ndim != 2 or x.dtype != torch.bfloat16:
        return None
    from vllm.model_executor.layers.lossless_pack import _lookup
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    greedy_samplers = (RejectionSampler,)
    if envs.VLLM_ROCM_ML5_GFX1151_TREE4:
        from .tree4_runtime import TreeRejectionSampler

        greedy_samplers += (TreeRejectionSampler,)
    if envs.VLLM_ROCM_ML5_GFX1151_RUNNER_UP:
        from .adapt_rows import RunnerUpRejectionSampler

        greedy_samplers += (RunnerUpRejectionSampler,)
    sampler = runner.sampler
    worker = runner.prompt_logprobs_worker
    slots = batch.idx_mapping_np
    bits = _single_grammar(runner, batch, grammar_output)
    ok = (
        type(sampler) is Sampler
        and worker is not None
        and not sampler.return_sampling_mask
        and runner.vocab_size == 262144
        and runner.batch_sharder is None
        and m == batch.logits_indices.numel()
        and standard_verification(runner.speculative_config)
        and (
            runner.rejection_sampler is None
            or type(runner.rejection_sampler) in greedy_samplers
        )
        and eligible(
            slots,
            sampler.sampling_states.temperature.np,
            sampler.needs_logits_processing,
            worker.uses_prompt_logprobs,
            logprobs_dims=sampler.get_logprobs_dims(slots),
            prompt_scores=not worker.token_id_scores.keys().isdisjoint(batch.req_ids),
            masked=(
                runner.masked_token_ids is not None
                or (
                    (batch.has_structured_output_reqs or grammar_output is not None)
                    and bits is None
                )
            ),
            replay=sampler.trace_replay_state is not None,
        )
    )
    logger.debug("Certified head step M=%d eligible=%d slots=%s", m, ok, slots)
    if not ok or torch.cuda.is_current_stream_capturing():
        # Host eligibility must never be frozen into a replay. The normal
        # runner samples eagerly outside the captured decoder.
        return None
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.models.mistral.mistral_large5.amd.model import (
        MistralLarge5ForCausalLM,
        MistralLarge5ForConditionalGeneration,
    )

    # Only these concrete compute_logits implementations call the vanilla
    # LM head without embedding bias or further transforms.
    model = runner.model
    if type(model) is MistralLarge5ForConditionalGeneration:
        model = model.language_model
    if type(model) is not MistralLarge5ForCausalLM:
        logger.debug("Bypassing unfamiliar target %s", type(model))
        return None
    processor, layer = model.logits_processor, model.lm_head
    if (
        type(processor) is not LogitsProcessor
        or type(layer) is not ParallelLMHead
        or not plain_projection(processor, layer, lora=runner.lora_config)
    ):
        logger.debug(
            "Bypassing transformed projection %s %s %s",
            type(processor),
            type(layer),
            processor.head_dtype,
        )
        return None
    head = getattr(layer, "_certified_mx8", None)
    if head is None:
        entry = _lookup(layer.weight)
        head = entry.certified if entry else None
    elif not head.matches(layer):
        return None
    if head is None or not head.ready:
        return None
    if bits is not None:
        from vllm.utils.torch_utils import async_tensor_h2d

        mask = async_tensor_h2d(bits, device=x.device)
    else:
        mask = None
    if live == m:
        return head(x, grammar=mask)
    # Skipped drafts are -1, so no one reads the logits past the live rows.
    logits = x.new_empty((m, head.v), dtype=torch.float32)
    logits[:live] = head(x[:live], grammar=None if mask is None else mask[:live])
    return logits
