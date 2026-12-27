# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One launch in place of the c1 MTP3 staging on gfx950.

A steady window verifies the three drafts of a single decoding request. Its inputs,
block tables, slots and attention metadata live in persistent buffers that the
captured graphs read, and follow from the request slot and its state on the GPU.
`_stage` writes all of them. The second and third draft pass share one graph, and
`_draft_step` refreshes the metadata of each inside it.

The first steady window runs the stock builders, then this kernel, and compares every
buffer. Any difference keeps the stock path. So does every window that is not steady.
"""

import dataclasses
import functools
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.input_batch import InputBatch

logger = init_logger(__name__)

ROWS = 4  # one sampled token and three drafts
STATES = 4  # recurrent cache groups, each with one state per row


class Layout(NamedTuple):
    slot_stride: int  # of the slot mappings, between cache groups
    state_block: int  # tokens per block of the recurrent groups
    page: int  # tokens per block of the attention group
    pages: int  # blocks per request of the attention group
    fine: int  # tokens per kernel block of the index cache
    split: int  # kernel blocks per block
    spread: int  # distance of two blocks in kernel blocks


@triton.jit(do_not_specialize=["slot", "prompt", "blocks"])
def _stage_kernel(
    done,
    last,
    drafts,
    accepted,
    ids,
    pos,
    lengths,
    starts,
    padding,
    slots,
    src_a,
    src_b,
    src_c,
    src_d,
    row_a,
    row_b,
    row_c,
    row_d,
    state_a,
    state_b,
    state_c,
    state_d,
    accepted_out,
    masks,
    spec_starts,
    spec_tokens,
    src,
    row,
    fine_row,
    fine_rows,
    index_slots,
    index_lengths,
    index_request,
    index_rows,
    requests,
    draft_requests,
    counts,
    slot,
    prompt,
    blocks,
    STRIDE: tl.constexpr,
    STATE_BLOCK: tl.constexpr,
    PAGE: tl.constexpr,
    PAGES: tl.constexpr,
    FINE: tl.constexpr,
    SPLIT: tl.constexpr,
    SPREAD: tl.constexpr,
    WIDTH: tl.constexpr,
):
    part = tl.program_id(0)
    if part == 0:
        i = tl.arange(0, 4)
        n = tl.load(done + slot)
        at = n + i
        tl.store(pos + i, at.to(tl.int64))
        tl.store(lengths, n + 4)
        tl.store(starts, 0)
        tl.store(starts + 1, 4)
        tl.store(padding + i, 0)
        draft = tl.load(drafts + slot * 3 + i, i < 3, other=-1)
        if n >= prompt:
            tl.store(ids, tl.load(last + slot).to(tl.int32))
        if n + 4 > prompt:
            tl.store(ids + 1 + i, draft.to(tl.int32), i < 3)
        tl.store(counts, tl.sum((draft != -1).to(tl.int32), axis=0).to(tl.int64))
        tl.store(accepted_out, tl.load(accepted + slot))
        tl.store(masks, 1)
        tl.store(spec_starts, 0)
        tl.store(spec_starts + 1, 4)
        tl.store(spec_tokens + i, i)
        col, off = at // STATE_BLOCK, at % STATE_BLOCK
        for g in tl.static_range(4):
            if g == 0:
                s, r, t = src_a, row_a, state_a
            elif g == 1:
                s, r, t = src_b, row_b, state_b
            elif g == 2:
                s, r, t = src_c, row_c, state_c
            else:
                s, r, t = src_d, row_d, state_d
            value = tl.load(s + slot * 4 + i)
            tl.store(r + i, value)
            tl.store(t + i, value)
            block = tl.load(s + slot * 4 + col).to(tl.int64)
            tl.store(slots + g * STRIDE + i, block * STATE_BLOCK + off)
        block = tl.load(src + slot * PAGES + at // PAGE).to(tl.int64)
        tl.store(slots + 4 * STRIDE + i, block * PAGE + at % PAGE)
        fine = block * SPREAD + at % PAGE // FINE
        tl.store(index_slots + i, fine * FINE + at % FINE)
        tl.store(index_lengths + i, at + 1)
        tl.store(index_request, 4)
        tl.store(index_rows + i, 1)
        tl.store(requests + i, 0)
        tl.store(draft_requests + i, 0)
    else:
        b = (part - 1) * 64 + tl.arange(0, 64)
        k = tl.arange(0, WIDTH)
        new = tl.load(src + slot * PAGES + b, b < blocks, other=0)
        old = tl.load(row + b, b < PAGES, other=0)
        tl.store(row + b, new, b < blocks)
        table = tl.where(b < blocks, new, old)
        names = table[:, None] * SPREAD + k[None, :]
        to = b[:, None] * SPLIT + k[None, :]
        inside = (b[:, None] < PAGES) & (k[None, :] < SPLIT)
        tl.store(fine_row + to, names, inside)
        for q in tl.static_range(4):
            tl.store(fine_rows + q * PAGES * SPLIT + to, names, inside)


@triton.jit
def _draft_step_kernel(
    idx,
    pos,
    lengths,
    src,
    row,
    slots,
    fine_row,
    fine_rows,
    index_slots,
    index_lengths,
    index_request,
    index_rows,
    requests,
    step_out,
    STEP: tl.constexpr,
    PAGE: tl.constexpr,
    PAGES: tl.constexpr,
    FINE: tl.constexpr,
    SPLIT: tl.constexpr,
    SPREAD: tl.constexpr,
    WIDTH: tl.constexpr,
):
    part = tl.program_id(0)
    if part == 0:
        slot = tl.load(idx)
        at = tl.load(pos)
        live = slot >= 0
        block = tl.load(src + tl.where(live, slot, 0) * PAGES + at // PAGE)
        block = block.to(tl.int64)
        fine = block * SPREAD + at % PAGE // FINE
        tl.store(slots, tl.where(live, block * PAGE + at % PAGE, -1))
        tl.store(index_slots, tl.where(live, fine * FINE + at % FINE, -1))
        tl.store(index_lengths, tl.load(lengths))
        tl.store(index_request, 1)
        tl.store(index_rows, 1)
        tl.store(requests, 0)
        tl.store(step_out, STEP)
    else:
        b = (part - 1) * 64 + tl.arange(0, 64)
        k = tl.arange(0, WIDTH)
        table = tl.load(row + b, b < PAGES, other=0)
        names = table[:, None] * SPREAD + k[None, :]
        to = b[:, None] * SPLIT + k[None, :]
        inside = (b[:, None] < PAGES) & (k[None, :] < SPLIT)
        tl.store(fine_row + to, names, inside)
        tl.store(fine_rows + to, names, inside)


def stage(at_: Layout, tensors: Sequence[torch.Tensor], *ints: int) -> None:
    _stage_kernel[(1 + triton.cdiv(at_.pages, 64),)](
        *tensors, *ints, *at_, triton.next_power_of_2(at_.split), num_warps=1
    )


def draft_step(at_: Layout, tensors: Sequence[torch.Tensor], step: int) -> None:
    _draft_step_kernel[(1 + triton.cdiv(at_.pages, 64),)](
        *tensors, step, *at_[2:], triton.next_power_of_2(at_.split), num_warps=1
    )


class _Bound(NamedTuple):
    layout: Layout
    tensors: list[torch.Tensor]  # all but the draft count
    batch: InputBatch  # of the first steady window, for its constant fields
    tables: tuple[torch.Tensor, ...]
    slots: torch.Tensor
    metadata: dict[str, Any]
    groups: int  # id of the attention groups


# The first entry of `tensors` that the kernel writes.
OUTPUTS = 4
SOURCES = (10, 11, 12, 13, 26)
TABLES = (14, 15, 16, 17, 27)


def create(runner) -> "Window | None":
    from .gfx950_draft_window import one_graph

    eligible = runner.speculator is not None and one_graph(runner.vllm_config)
    return Window(runner) if eligible else None


class Window:
    """Steady windows of one runner. Takes the place of the stock staging calls."""

    def __init__(self, runner):
        self.runner = runner
        self.bound: _Bound | None = None
        self.broken = False
        self.steady = False  # the current window, before binding
        self.live: InputBatch | None = None
        self.counts: torch.Tensor | None = None
        slots = torch.arange(runner.max_num_reqs, device=runner.device)
        self.slots = slots[:, None].expand(-1, ROWS).contiguous()
        self._prepare_attn = runner.prepare_attn
        runner.prepare_attn = self.prepare_tables
        speculator = runner.speculator
        self._step = speculator._fused_decode_step
        self._run = speculator._run_fused_multi_step_decode
        speculator._fused_decode_step = self.draft_step
        speculator._run_fused_multi_step_decode = self.run_drafts
        self.draft_graph = self.compiled = False
        logger.info("gfx950 c1 window staging is on")

    def _is_steady(self, schedule, batch, desc) -> bool:
        r = self.runner
        state = r.model_state
        return (
            not self.broken
            and len(batch.req_ids) == 1
            and batch.num_tokens == desc.num_tokens == ROWS
            and desc.cg_mode == CUDAGraphMode.FULL
            and (desc.num_reqs or 1) == 1
            and not batch.has_prefill
            and batch.num_draft_tokens_np is not None
            and batch.num_draft_tokens_np[0] == ROWS - 1
            and bool(schedule.scheduled_spec_decode_tokens)
            and not schedule.mamba_prefill_checkpoints
            and state.num_new_sampled_tokens_per_step == 1
            and not getattr(state, "prefix_caching", True)
            and not state._use_replayssm_trackers
            and state.recoverssm is None
            and r.adaptive_verification is None
            and r.draft_early_exit is None
            and r.fast_prefill is None
            and r.pcp_manager is None
            and r.lora_config is None
            and r.dcp_size == 1
            and not r.use_pp
            and r.model_config.rswa_window is None
            and not r.block_tables.has_sliding_window_groups
            and r.block_tables._num_dirty_rows <= 1
            and r._resolve_consensus is None
        )

    def try_batch(self, runner, schedule, batch, desc) -> InputBatch | None:
        self.live = self.counts = None
        self.steady = self._is_steady(schedule, batch, desc)
        if not self.steady or self.bound is None:
            return None
        slot = int(batch.idx_mapping_np[0])
        used = runner.block_tables.num_blocks.np[:, slot]
        if (used[:STATES] != ROWS).any():
            self.steady = False
            return None
        self.counts = self._launch(slot, int(batch.prefill_len_np[0]), int(used[-1]))
        computed = runner.req_states.num_computed_tokens_np[batch.idx_mapping_np]
        upper = (computed + ROWS).astype(np.int32)
        for item in self.bound.metadata.values():
            if hasattr(item, "max_seq_len"):
                item.max_seq_len = int(upper[0])
        self.live = dataclasses.replace(
            self.bound.batch,
            req_ids=batch.req_ids,
            idx_mapping=self.slots[slot, :1],
            idx_mapping_np=batch.idx_mapping_np,
            expanded_idx_mapping=self.slots[slot],
            num_scheduled_tokens=batch.num_scheduled_tokens,
            num_draft_tokens_per_req=batch.num_draft_tokens_np,
            seq_lens_cpu_upper_bound=torch.from_numpy(upper),
            num_computed_tokens_np=computed,
            prefill_len_np=batch.prefill_len_np,
            num_computed_prefill_tokens_np=batch.num_computed_prefill_tokens_np,
            is_prefilling_np=batch.is_prefilling_np,
            prefill_runs_as_decode_np=batch.prefill_runs_as_decode_np,
            decode_graph_eligible=batch.decode_graph_eligible,
            max_seq_len_np=batch.max_seq_len_np,
            has_structured_output_reqs=schedule.has_structured_output_requests,
        )
        logger.info_once("gfx950 c1 window staging serves")
        return self.live

    def _launch(self, slot: int, prompt: int, blocks: int) -> torch.Tensor:
        assert self.bound is not None
        # A fresh tensor: the last window's count may still be on its way to the host.
        counts = torch.empty(1, dtype=torch.int64, device=self.runner.device)
        tensors = [*self.bound.tensors, counts]
        stage(self.bound.layout, tensors, slot, prompt, blocks)
        return counts

    def prepare_tables(self, input_batch):
        if self.live is input_batch and self.bound is not None:
            return self.bound.tables, self.bound.slots
        return self._prepare_attn(input_batch)

    def prepare(self, batch, mode, tables, slots, groups, config, for_capture=False):
        bound = self.bound
        if (
            self.live is batch
            and bound is not None
            and mode == CUDAGraphMode.FULL
            and id(groups) == bound.groups
        ):
            return bound.metadata.copy()
        metadata = self.runner.model_state.prepare_attn(
            batch, mode, tables, slots, groups, config, for_capture=for_capture
        )
        if self.steady and bound is None and not for_capture:
            self._bind(batch, tables, slots, groups, metadata)
        return metadata

    def take(self, batch):
        if self.live is not batch or self.counts is None:
            return None
        # All three drafts are verified, so the verified count is the drafted one.
        counts, self.counts = self.counts, None
        return counts, counts

    def _bind(self, batch, tables, slots, groups, metadata) -> None:
        """Compare one window with the stock builders, which have just run."""
        try:
            layout, tensors = self._collect(batch, tables, slots, groups, metadata)
        except (AssertionError, AttributeError, KeyError, ValueError) as e:
            self.broken = True
            logger.warning("c1 window staging is off, unexpected metadata: %r", e)
            return
        out = [t for i, t in enumerate(tensors) if i >= OUTPUTS and i not in SOURCES]
        want = [t.clone() for t in out]
        self.bound = _Bound(
            layout, tensors, batch, tables, slots, metadata.copy(), id(groups)
        )
        r = self.runner
        slot = int(batch.idx_mapping_np[0])
        # Values the comparison must not find by luck. Block tables keep their tails.
        for i, t in enumerate(tensors):
            if i >= OUTPUTS and i not in (*SOURCES, *TABLES):
                t.logical_not_() if t.dtype == torch.bool else t.fill_(77)
        counts = self._launch(
            slot,
            int(batch.prefill_len_np[0]),
            int(r.block_tables.num_blocks.np[-1, slot]),
        )
        drafted = (r.req_states.draft_tokens[batch.idx_mapping] != -1).sum(-1)
        same = [torch.equal(a, b) for a, b in zip(want, out, strict=True)]
        if all(same) and torch.equal(counts, drafted):
            logger.info("gfx950 c1 window staging matched the stock builders")
            return
        for a, b in zip(want, out, strict=True):
            b.copy_(a)
        self.bound, self.broken = None, True
        logger.warning("c1 window staging is off, buffers differ: %s", same)

    def _collect(self, batch, tables, slots, groups, metadata):
        r = self.runner
        states, paged = groups[:STATES], groups[STATES]
        assert len(groups) == len(tables) == STATES + 1
        gdn = [metadata[g[0].layer_names[0]] for g in states]
        index_group = next(g for g in paged if g.kernel_block_size is not None)
        index = metadata[index_group.layer_names[0]]
        # The draft layer has its own group when its cache has another type.
        mqa = [metadata[g.layer_names[0]] for g in paged if g is not index_group]
        assert 1 <= len(mqa) <= 2
        root, decode = gdn[0], index.decode
        for item in gdn:
            assert item.num_spec_decodes == 1
            assert item.uniform_spec_sequence_length == ROWS
            assert (
                item.num_accepted_tokens.data_ptr()
                == root.num_accepted_tokens.data_ptr()
            )
            assert item.spec_token_indx.data_ptr() == root.spec_token_indx.data_ptr()
            assert (
                item.spec_sequence_masks.data_ptr()
                == root.spec_sequence_masks.data_ptr()
            )
            assert (
                item.spec_query_start_loc.data_ptr()
                == root.spec_query_start_loc.data_ptr()
            )
        known = {id(v) for v in (*gdn, index, *mqa)}
        assert known == {id(v) for v in metadata.values()}
        sources = [t.gpu for t in r.block_tables.block_tables]
        sizes = r.block_tables.block_sizes
        pages = sources[STATES].shape[1]
        split = index_group.kv_cache_spec.block_size // index_group.kernel_block_size
        layout = Layout(
            slot_stride=slots.stride(0),
            state_block=sizes[0],
            page=sizes[STATES],
            pages=pages,
            fine=index_group.kernel_block_size,
            split=split,
            spread=index_group.kernel_block_stride or split,
        )
        assert len(set(sizes[:STATES])) == 1
        assert all(t.shape[1] == t.stride(0) == ROWS for t in sources[:STATES])
        assert sources[STATES].stride(0) == pages
        for item in mqa:
            assert item.block_table.data_ptr() == tables[STATES].data_ptr()
            assert item.seq_lens.data_ptr() == batch.seq_lens.data_ptr()
            assert item.query_start_loc.data_ptr() == batch.query_start_loc.data_ptr()
        assert index.block_table.shape == (1, pages * split)
        assert decode.block_table.shape == (ROWS, pages * split)
        tensors = [
            r.req_states.num_computed_tokens.gpu,
            r.req_states.last_sampled_tokens,
            r.req_states.draft_tokens,
            r.model_state.num_accepted_tokens_gpu,
            batch.input_ids,
            batch.positions,
            batch.seq_lens,
            batch.query_start_loc[:2],
            batch.is_padding,
            slots,
            *sources[:STATES],
            *(t[0, :ROWS] for t in tables[:STATES]),
            *(g.spec_state_indices_tensor[0] for g in gdn),
            root.num_accepted_tokens,
            root.spec_sequence_masks,
            root.spec_query_start_loc,
            root.spec_token_indx,
            sources[STATES],
            tables[STATES][0],
            index.block_table[0],
            decode.block_table,
            index.slot_mapping,
            decode.seq_lens,
            decode.per_req_decode_lens,
            decode.decode_lens,
            mqa[0].token_to_req,
            mqa[-1].token_to_req,
        ]
        assert [t.numel() for t in tensors[22:26]] == [1, 1, 2, ROWS]
        assert [t.numel() for t in tensors[30:]] == [ROWS, ROWS, 1, ROWS, ROWS, ROWS]
        return layout, tensors

    def _compile(self) -> None:
        """Build the staging kernel in the eager pass before the graphs are captured."""
        r = self.runner
        (groups,) = [g for g in r.speculator.attn_groups if g]
        group = next((g for g in groups if g.kernel_block_size is not None), None)
        tables = r.block_tables
        if self.compiled or group is None or len(tables.block_tables) != STATES + 1:
            return
        self.compiled = True
        cap, pages = r.max_num_reqs, tables.block_tables[STATES].gpu.shape[1]
        split = group.kv_cache_spec.block_size // group.kernel_block_size
        layout = Layout(
            slot_stride=tables.slot_mappings.stride(0),
            state_block=tables.block_sizes[0],
            page=tables.block_sizes[STATES],
            pages=pages,
            fine=group.kernel_block_size,
            split=split,
            spread=group.kernel_block_stride or split,
        )
        wide = pages * split
        long, bool_ = torch.int64, torch.bool
        zeros = functools.partial(torch.zeros, device=r.device)
        ints = functools.partial(zeros, dtype=torch.int32)
        tensors = [
            ints(cap),
            zeros(cap, 1, dtype=long),
            zeros(cap, ROWS - 1, dtype=long),
            ints(cap),
            ints(ROWS),
            zeros(ROWS, dtype=long),
            ints(1),
            ints(2),
            zeros(ROWS, dtype=bool_),
            zeros(STATES + 1, layout.slot_stride, dtype=long),
            *(ints(cap, ROWS) for _ in range(STATES)),
            *(ints(ROWS) for _ in range(2 * STATES)),
            ints(1),
            zeros(1, dtype=bool_),
            ints(2),
            ints(ROWS),
            ints(cap, pages),
            ints(pages),
            ints(wide),
            ints(ROWS, wide),
            zeros(ROWS, dtype=long),
            ints(ROWS, 1),
            ints(1),
            ints(ROWS),
            ints(ROWS),
            ints(ROWS),
            zeros(1, dtype=long),
        ]
        stage(layout, tensors, 0, 0, 0)

    def draft_step(
        self,
        num_reqs,
        num_tokens_padded,
        attn_metadata,
        slot_mappings,
        num_tokens_across_dp,
        cudagraph_runtime_mode,
        num_speculative_steps,
        update_metadata,
        step=None,
    ):
        spec = self.runner.speculator
        args = (
            num_reqs,
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
            num_speculative_steps,
        )
        if (
            num_reqs != 1
            or num_tokens_padded != 1
            or attn_metadata is None
            or not update_metadata
            or step is None
            or cudagraph_runtime_mode != CUDAGraphMode.FULL
        ):
            if num_reqs == 1 and attn_metadata is not None:
                self._compile()
            self._step(*args, update_metadata=update_metadata, step=step)
            return
        (groups,) = [g for g in spec.attn_groups if g]
        index_group = next(g for g in groups if g.kernel_block_size is not None)
        mqa_group = next(g for g in groups if g.kernel_block_size is None)
        index = attn_metadata[index_group.layer_names[0]]
        mqa = attn_metadata[mqa_group.layer_names[0]]
        tables = self.runner.block_tables
        source = tables.block_tables[STATES].gpu
        split = index_group.kv_cache_spec.block_size // index_group.kernel_block_size
        layout = Layout(
            slot_stride=0,
            state_block=0,
            page=tables.block_sizes[STATES],
            pages=source.shape[1],
            fine=index_group.kernel_block_size,
            split=split,
            spread=index_group.kernel_block_stride or split,
        )
        buffers = spec.input_buffers
        tensors = [
            spec.idx_mapping,
            buffers.positions,
            buffers.seq_lens,
            source,
            mqa.block_table[0],
            mqa.slot_mapping,
            index.block_table[0],
            index.decode.block_table,
            index.slot_mapping,
            index.decode.seq_lens,
            index.decode.per_req_decode_lens,
            index.decode.decode_lens,
            mqa.token_to_req,
            spec.current_draft_step,
        ]
        draft_step(layout, tensors, step)
        self.draft_graph = True
        spec._decode(*args)

    def run_drafts(self, num_reqs, skip_attn, batch_desc, *args):
        spec = self.runner.speculator
        if (
            num_reqs == 1
            and self.draft_graph
            and batch_desc.cg_mode == CUDAGraphMode.FULL
        ):
            # The graph maps the block table itself.
            spec.decode_cudagraph_manager.run_fullgraph(batch_desc)
            return
        self._run(num_reqs, skip_attn, batch_desc, *args)
