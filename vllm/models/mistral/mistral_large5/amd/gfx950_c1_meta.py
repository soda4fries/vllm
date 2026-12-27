# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Refresh all c1 replay metadata after v2's gather, retaining capture addresses."""

import functools

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)


@triton.jit
def _refresh(
    slot,
    counts,
    accepted,
    drafts,
    a,
    b,
    c,
    d,
    w,
    x,
    y,
    z,
    dst,
    mask,
    starts,
    rows,
    tokens,
):
    i = tl.arange(0, 4)
    tl.store(w + i, tl.load(a + i))
    tl.store(x + i, tl.load(b + i))
    tl.store(y + i, tl.load(c + i))
    tl.store(z + i, tl.load(d + i))
    tl.store(rows + i, i)
    tl.store(tokens + i, 0)
    tl.store(starts, 0)
    tl.store(starts + 1, 4)
    tl.store(mask, 1)
    s = tl.load(slot)
    tl.store(dst, tl.load(accepted + s))
    n = tl.sum(
        (tl.load(drafts + s * 3 + i, i < 3, other=-1) != -1).to(tl.int32), axis=0
    )
    tl.store(counts, n)


@functools.cache
def _build():
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import range_constexpr

    @flyc.kernel(known_block_size=[64, 1, 1])
    def refresh(
        slot: fx.Tensor,
        counts: fx.Tensor,
        accepted: fx.Tensor,
        drafts: fx.Tensor,
        a: fx.Tensor,
        b: fx.Tensor,
        c: fx.Tensor,
        d: fx.Tensor,
        w: fx.Tensor,
        x: fx.Tensor,
        y: fx.Tensor,
        z: fx.Tensor,
        dst: fx.Tensor,
        mask: fx.Tensor,
        starts: fx.Tensor,
        rows: fx.Tensor,
        tokens: fx.Tensor,
    ):
        i = fx.Int32(fx.thread_idx.x)
        if i < fx.Int32(4):
            w[i] = fx.Int32(a[i])
            x[i] = fx.Int32(b[i])
            y[i] = fx.Int32(c[i])
            z[i] = fx.Int32(d[i])
            rows[i] = i
            tokens[i] = fx.Int32(0)
        if i == 0:
            starts[0] = fx.Int32(0)
            starts[1] = fx.Int32(4)
            mask[0] = fx.Int8(1)
            s = fx.Int32(slot[0])
            dst[0] = fx.Int32(accepted[s])
            n = fx.Int32(0)
            for j in range_constexpr(3):
                n = n + (fx.Int64(drafts[s * 3 + j]) != fx.Int64(-1)).select(
                    fx.Int32(1), fx.Int32(0)
                )
            counts[0] = fx.Int64(n)

    @flyc.jit
    def launch(
        slot: fx.Tensor,
        counts: fx.Tensor,
        accepted: fx.Tensor,
        drafts: fx.Tensor,
        a: fx.Tensor,
        b: fx.Tensor,
        c: fx.Tensor,
        d: fx.Tensor,
        w: fx.Tensor,
        x: fx.Tensor,
        y: fx.Tensor,
        z: fx.Tensor,
        dst: fx.Tensor,
        mask: fx.Tensor,
        starts: fx.Tensor,
        rows: fx.Tensor,
        tokens: fx.Tensor,
        stream: fx.Stream,
    ):
        refresh(
            slot,
            counts,
            accepted,
            drafts,
            a,
            b,
            c,
            d,
            w,
            x,
            y,
            z,
            dst,
            mask,
            starts,
            rows,
            tokens,
        ).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


def kernel(backend, device):
    if backend == "triton":

        def triton_run(args):
            _refresh[(1,)](*args, num_warps=1)

        return triton_run
    if backend != "flydsl":
        raise ValueError(backend)
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    launch = _build()

    def run(args):
        _run_compiled(
            launch,
            *args,
            fx.Stream(torch.cuda.current_stream(device)),
            specialization_key=(device.index,),
        )

    return run


class Metadata:
    """One real full-graph batch binds the buffers via the stock builder.

    The builders own the replay buffers for the lifetime of the
    graph. Overwrite even the constants, since intervening prefills or other
    batch sizes can reuse them. No prefill, eager, or capture path changes.
    """

    def __init__(self, runner, backend):
        self.runner = runner
        self.run = kernel(backend, runner.device)

        # Compile before the JIT monitor starts. All replay arguments are
        # contiguous from offset zero or an aligned row of four int64 slots.
        def scratch(n, dtype=torch.int32):
            return torch.zeros(n, dtype=dtype, device=runner.device)

        self.run(
            (
                scratch(1, torch.int64),
                scratch(1, torch.int64),
                scratch(1),
                scratch(3, torch.int64),
                *(scratch(4) for _ in range(8)),
                scratch(1),
                scratch(1, torch.int8),
                scratch(2),
                scratch(4),
                scratch(4),
            )
        )
        logger.info("A7 warmed GDN metadata %s", backend)
        self.bound = None
        self.pending = None
        self.logged = False

    def _bind(self, md, tables, batch, groups):
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

        from .sparse_mqa import SparseMQAMetadata

        gdn = []
        src = []
        mqa = []
        seen = set()
        for table, group_list in zip(tables, groups):
            for group in group_list:
                for name in group.layer_names:
                    item = md.get(name)
                    if id(item) in seen or item is None:
                        continue
                    seen.add(id(item))
                    if isinstance(item, GDNAttentionMetadata):
                        gdn.append(item)
                        src.append(table[0, :4])
                    elif isinstance(item, SparseMQAMetadata):
                        assert item.block_table.data_ptr() == table.data_ptr()
                        mqa.append(item)
                    else:
                        raise ValueError(type(item))
        if len(gdn) != 4 or not mqa or len(seen) != len({id(v) for v in md.values()}):
            raise ValueError(f"unexpected c1 metadata {len(gdn)} GDN, {len(mqa)} MQA")
        root = gdn[0]
        for item in gdn:
            assert item.num_spec_decodes == 1 and item.uniform_spec_sequence_length == 4
            assert item.spec_state_indices_tensor.shape == (1, 4)
            for field in (
                "num_accepted_tokens",
                "spec_sequence_masks",
                "spec_query_start_loc",
                "spec_token_indx",
            ):
                assert (
                    getattr(item, field).data_ptr() == getattr(root, field).data_ptr()
                )
        for item in mqa:
            assert item.token_to_req.data_ptr() == mqa[0].token_to_req.data_ptr()
            assert item.seq_lens.data_ptr() == batch.seq_lens.data_ptr()
            assert item.query_start_loc.data_ptr() == batch.query_start_loc.data_ptr()
        r = self.runner
        dst = [g.spec_state_indices_tensor[0] for g in gdn]
        args = (
            r.model_state.num_accepted_tokens_gpu,
            r.req_states.draft_tokens.view(-1),
            *src,
            *dst,
            root.num_accepted_tokens,
            root.spec_sequence_masks.view(torch.int8),
            root.spec_query_start_loc,
            root.spec_token_indx,
            mqa[0].token_to_req,
        )
        assert all(t.is_contiguous() for t in args)
        assert [t.numel() for t in args[2:]] == [4] * 8 + [1, 1, 2, 4, 4]
        assert args[1].dtype == torch.int64 and args[1].numel() == 3 * args[0].numel()
        return args

    def prepare(self, batch, mode, tables, slots, groups, config, for_capture=False):
        state = self.runner.model_state

        def original():
            return state.prepare_attn(
                batch, mode, tables, slots, groups, config, for_capture=for_capture
            )

        if (
            for_capture
            or mode != CUDAGraphMode.FULL
            or batch.num_reqs_after_padding != 1
            or batch.num_tokens_after_padding != 4
            or batch.num_draft_tokens != 3
            or batch.has_prefill
            or batch.cu_num_logits is not self.runner._c1_stage.cu
            or state.prefix_caching
            or state._use_replayssm_trackers
            or state.recoverssm is not None
        ):
            return original()
        key = (
            id(groups),
            id(config),
            *(t.data_ptr() for t in tables),
            slots.data_ptr(),
            batch.seq_lens.data_ptr(),
            batch.query_start_loc.data_ptr(),
        )
        counts = torch.empty(1, dtype=torch.int64, device=batch.idx_mapping.device)
        if self.bound is None:
            if any(g.kernel_block_size is not None for gs in groups for g in gs):
                return original()
            md = original()
            args = self._bind(md, tables, batch, groups)
            old = [t.clone() for t in args[6:]]
            self.run((batch.idx_mapping, counts, *args))
            assert all(torch.equal(a, b) for a, b in zip(old, args[6:]))
            assert torch.equal(
                counts,
                (self.runner.req_states.draft_tokens[batch.idx_mapping] != -1).sum(-1),
            )
            self.bound = key, md, args
            logger.info("A7 GDN c1 metadata M=4 matched original")
        else:
            saved, md, args = self.bound
            if key != saved:
                return original()
            self.run((batch.idx_mapping, counts, *args))
            if not self.logged:
                logger.info("A7 GDN c1 metadata fused replay")
                self.logged = True
        self.pending = batch, counts
        return md.copy()

    def take(self, batch):
        if self.pending is None or self.pending[0] is not batch:
            return None
        _, counts = self.pending
        self.pending = None
        # All three slots enter verification. The number of real proposals
        # cannot exceed that width, including forced rejection and -1 tails.
        return counts, counts
