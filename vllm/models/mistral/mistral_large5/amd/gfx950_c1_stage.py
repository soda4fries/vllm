# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build the next c1 verification batch in the target graph's persistent buffers."""

import functools
import os

import numpy as np
import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.input_batch import InputBatch

logger = init_logger(__name__)


@triton.jit(do_not_specialize=["prompt"], do_not_specialize_on_alignment=["prompt"])
def _stage(
    slot,
    done,
    last,
    drafts,
    ids,
    pos,
    lengths,
    starts,
    prompt,
    CAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    s = tl.load(slot)
    n = tl.load(done + s)
    tl.store(starts + i, tl.where(i == 0, 0, 4), mask=i <= CAP)
    tl.store(lengths + i, tl.where(i == 0, n + 4, 0), mask=i < CAP)
    tl.store(pos + i, n + i, mask=i < 4)
    t = tl.load(last + s)
    tl.store(ids, t, mask=n >= prompt)
    tail = tl.load(drafts + 3 * s + i, mask=i < 3, other=0)
    tl.store(ids + 1 + i, tail, mask=(i < 3) & (n + 4 > prompt))


@functools.cache
def _build(cap):
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    grid = (cap + 64) // 64

    @flyc.kernel(known_block_size=[64, 1, 1])
    def c1_prepare(
        slot: fx.Tensor,
        done: fx.Tensor,
        last: fx.Tensor,
        drafts: fx.Tensor,
        ids: fx.Tensor,
        pos: fx.Tensor,
        lengths: fx.Tensor,
        starts: fx.Tensor,
        prompt: fx.Int32,
    ):
        i = fx.Int32(fx.thread_idx.x) + fx.Int32(fx.block_idx.x) * 64
        s = fx.Int32(slot[0])
        n = fx.Int32(done[s])
        if i <= fx.Int32(cap):
            starts[i] = (i == 0).select(fx.Int32(0), fx.Int32(4))
        if i < fx.Int32(cap):
            lengths[i] = (i == 0).select(n + 4, fx.Int32(0))
        if i < fx.Int32(4):
            pos[i] = fx.Int64(n + i)
        if i == 0:  # noqa: SIM102 - device predicates
            if n >= prompt:
                ids[0] = fx.Int32(last[s])
        if i < fx.Int32(3):  # noqa: SIM102 - device predicates
            if n + 4 > prompt:
                ids[i + 1] = fx.Int32(drafts[s * 3 + i])

    @flyc.jit
    def launch(
        slot: fx.Tensor,
        done: fx.Tensor,
        last: fx.Tensor,
        drafts: fx.Tensor,
        ids: fx.Tensor,
        pos: fx.Tensor,
        lengths: fx.Tensor,
        starts: fx.Tensor,
        prompt: fx.Int32,
        stream: fx.Stream,
    ):
        c1_prepare(slot, done, last, drafts, ids, pos, lengths, starts, prompt).launch(
            grid=(grid, 1, 1), block=(64, 1, 1), stream=stream
        )

    return launch


def kernel(backend, cap, device):
    if backend == "triton":
        block = max(4, triton.next_power_of_2(cap + 1))

        def prepare(args, prompt):
            _stage[(1,)](*args, prompt, cap, block, num_warps=1)

        return prepare
    if backend != "flydsl":
        raise ValueError(backend)
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    launch = _build(cap)

    def run(args, prompt):
        _run_compiled(
            launch,
            *args,
            fx.Int32(prompt),
            fx.Stream(torch.cuda.current_stream(device)),
            specialization_key=(device.index, cap),
        )

    return run


class SingleRequestStage:
    """Reuse only shape constants. Slot, position, IDs and request state stay live."""

    def __init__(self, runner):
        from .gfx950_draft_window import enabled

        cfg = runner.vllm_config
        if not enabled(cfg, "NC_A7_PIPE") or not any(
            name.startswith("MistralLarge5") for name in cfg.model_config.architectures
        ):
            raise ValueError(
                "A7 staging requires ML5 TP1 MTP3 with the merged draft graph"
            )
        device = runner.device
        cap = runner.max_num_reqs
        self.backend = os.environ["NC_A7_STAGE"]
        slots = torch.arange(cap, dtype=torch.int64, device=device)
        slots = slots[:, None].expand(-1, 4).contiguous()
        self.slots = [(row[:1], row) for row in slots.unbind()]
        self.local = torch.arange(4, dtype=torch.int32, device=device)
        self.logits = self.local.long()
        self.cu = torch.tensor([0, 4], dtype=torch.int32, device=device)
        self.offsets = np.array([0, 4], dtype=np.int32)
        self.prepare = kernel(self.backend, cap, device)
        r = runner.req_states
        b = runner.input_buffers
        self.args = (
            r.num_computed_tokens.gpu,
            r.last_sampled_tokens.view(-1),
            r.draft_tokens.view(-1),
            b.input_ids,
            b.positions,
            b.seq_lens,
            b.query_start_loc,
        )
        # Warm up with scratch buffers, including the exact pointer dtypes.
        self.prepare((self.slots[0][0], *(torch.zeros_like(t) for t in self.args)), 7)
        self.first = True
        self.logged = False
        logger.info_once("A7 c1 staging warmed %s cap=%d", self.backend, cap)

    def try_batch(self, runner, schedule, batch, desc):
        if len(batch.req_ids) != 1 or batch.num_tokens != 4 or desc.num_tokens != 4:
            return None
        if self.first:
            self.first = False
            logger.info(
                "A7 c1 staging descriptor %s prefill=%s drafts=%s "
                "structured=%s checkpoints=%s",
                desc,
                batch.has_prefill,
                batch.num_draft_tokens_np,
                schedule.has_structured_output_requests,
                bool(schedule.mamba_prefill_checkpoints),
            )
        if (
            batch.has_prefill
            or batch.num_draft_tokens_np is None
            or batch.num_draft_tokens_np[0] != 3
            or not schedule.scheduled_spec_decode_tokens
            or runner.model_state.num_new_sampled_tokens_per_step != 1
            or runner.adaptive_verification is not None
            or runner.draft_early_exit is not None
            or runner.fast_prefill is not None
            or runner.model_config.rswa_window is not None
            or schedule.mamba_prefill_checkpoints
            or runner.pcp_manager is not None
        ):
            return None
        idx = int(batch.idx_mapping_np[0])
        if not 0 <= idx < len(self.slots):
            return None
        slot, expanded = self.slots[idx]
        b = runner.input_buffers
        if runner._resolve_consensus is not None:
            runner._resolve_consensus(runner.draft_context)
        self.prepare((slot, *self.args), int(batch.prefill_len_np[0]))
        if not self.logged:
            logger.info("A7 fused c1 staging %s M=4", self.backend)
            self.logged = True
        padded = desc.num_reqs or 1
        computed = runner.req_states.num_computed_tokens_np[batch.idx_mapping_np]
        upper = np.zeros(padded, dtype=np.int32)
        upper[0] = computed[0] + 4
        padding = b.is_padding[:4]
        if envs.VLLM_MOE_SKIP_PADDING:
            padding.zero_()
        offsets = self.offsets
        if padded != 1:
            offsets = np.full(padded + 1, 4, dtype=np.int32)
            offsets[0] = 0
        return InputBatch(
            req_ids=batch.req_ids,
            num_reqs=1,
            num_reqs_after_padding=padded,
            idx_mapping=slot,
            idx_mapping_np=batch.idx_mapping_np,
            expanded_idx_mapping=expanded,
            expanded_local_pos=self.local,
            num_scheduled_tokens=batch.num_scheduled_tokens,
            num_tokens=4,
            num_tokens_after_padding=4,
            num_draft_tokens=3,
            num_draft_tokens_per_req=batch.num_draft_tokens_np,
            query_start_loc=b.query_start_loc[: padded + 1],
            query_start_loc_np=offsets,
            seq_lens=b.seq_lens[:padded],
            seq_lens_cpu_upper_bound=torch.from_numpy(upper),
            dcp_local_seq_lens=None,
            num_computed_tokens_np=computed,
            prefill_len_np=batch.prefill_len_np,
            num_computed_prefill_tokens_np=batch.num_computed_prefill_tokens_np,
            is_prefilling_np=batch.is_prefilling_np,
            has_prefill=False,
            prefill_runs_as_decode_np=batch.prefill_runs_as_decode_np,
            decode_graph_eligible=batch.decode_graph_eligible,
            max_seq_len_np=batch.max_seq_len_np,
            input_ids=b.input_ids[:4],
            positions=b.positions[:4],
            is_padding=padding,
            logits_indices=self.logits,
            cu_num_logits=self.cu,
            cu_num_logits_np=self.offsets,
            has_structured_output_reqs=schedule.has_structured_output_requests,
            prompt_lens=None,
        )
