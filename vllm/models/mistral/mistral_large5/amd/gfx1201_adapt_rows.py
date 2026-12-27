# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive verify rows for one greedy MTP3 request on gfx1201 TP2 (experimental).

The first draft pass runs as usual. The other two are staged and wait until the
runner has queued everything else for the next target forward. Then the host reads
the scores of the last draft, and either runs one more pass or stops. The target
verifies only the drafts that were made, on the graph of that many rows.

A skipped draft is -1, the usual mark of an empty draft slot: the released
verifier rejects it, and the scheduler and the metrics ignore it. So this only
changes what is proposed. Both ranks read the scores of the same exchanged records,
so they take the same decision.

The rule only decides whether to make the next draft, from the scores of the ones
before it. It never drops a draft that was made, so a sampled request keeps its
output distribution, but not its text for a given seed.
"""

from dataclasses import replace
from typing import Any, cast

import torch

from vllm import envs
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.communication_op import tensor_model_parallel_all_gather
from vllm.logger import init_logger
from vllm.models.mistral.mistral_large5.amd.gfx1201_draft import local_best
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

logger = init_logger(__name__)
ROWS = 4
# Logistic fits on 26 archived trajectories: the chance that one more draft pass
# and row add a token, from the log-probabilities of the best and second pick of
# each draft so far. The first constants also hold the limits: stop below a 14%
# chance after one draft and below 20% after two.
AFTER_1 = (1.4656, 1.6356, -0.1351)
AFTER_2 = (0.4642, 1.3379, -0.069, 1.5051, -0.089)


def validate(vllm_config: VllmConfig) -> None:
    spec = vllm_config.speculative_config
    assert spec is not None
    if (
        not envs.VLLM_ROCM_ML5_GFX1201_DRAFT_WINNER
        or spec.rejection_sample_method not in ("standard", "synthetic")
        or spec.draft_sample_method == "probabilistic"
        or spec.enable_adaptive_verification
        or spec.uses_dynamic_speculative_decoding()
        or vllm_config.parallel_config.world_size_across_dp != 2
        or vllm_config.lora_config is not None
        or vllm_config.cache_config.enable_prefix_caching
    ):
        raise ValueError(
            "VLLM_ROCM_ML5_GFX1201_ADAPT_ROWS needs TP2 greedy MTP3 with the draft "
            "winner exchange, and no prefix cache or LoRA"
        )


@triton.jit
def _pick(Records, Vocab, Step, Out, LogP, half):
    """The best draft ID, and the log-probabilities of the two best for the host.
    One record per rank, see gfx1201_draft. A tie keeps the first rank."""
    rank = tl.arange(0, 2)
    top = tl.load(Records + rank * 4)
    p = tl.where(tl.load(Records + 4) > tl.load(Records), 1, 0)
    best = tl.max(top, axis=0)
    rest = tl.where(rank == p, tl.load(Records + rank * 4 + 2), top)
    mass = tl.sum(tl.exp(top - best) * tl.load(Records + rank * 4 + 3), axis=0)
    total = tl.log(mass)
    index = tl.load(Records + p * 4 + 1).to(tl.int32, bitcast=True)
    tl.store(Out, tl.load(Vocab + p * half + index))
    logp = LogP + tl.load(Step) * 2
    tl.store(logp, -total)
    tl.store(logp + 1, tl.max(rest, axis=0) - best - total)


@triton.jit(do_not_specialize=["drafts"], do_not_specialize_on_alignment=["Slots"])
def _publish(Drafts, InputIds, Slots, HostIds, drafts):
    """The window's drafts, -1 past the first `drafts`."""
    k = tl.arange(0, 4)
    mask = k < 3
    ids = tl.where(k < drafts, tl.load(Drafts + k, mask, 0), -1)
    tl.store(InputIds + 1 + k, ids, mask)
    tl.store(Slots + k, ids, mask)
    tl.store(HostIds + k, ids, mask)


def strong(logp: list[float], weights: tuple[float, ...]) -> bool:
    return weights[0] + sum(w * x for w, x in zip(weights[1:], logp)) > 0


class AdaptRowsMTPSpeculator(MTPSpeculator):
    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        super().__init__(vllm_config, device)
        validate(vllm_config)
        self.logp = torch.zeros((ROWS - 1, 2), dtype=torch.float32, pin_memory=True)
        self.host_ids = torch.zeros(ROWS - 1, dtype=torch.int64, pin_memory=True)
        # Before the first pass (sleep until then), and after the newest one (spin).
        self.begun, self.scored = torch.Event(blocking=True), torch.Event()
        # The request whose passes 2 and 3 are waiting.
        self.pending: str | None = None
        self.req_id: str | None = None

    def capture(self) -> None:
        super().capture()
        ids = torch.zeros(ROWS, dtype=torch.int32, device=self.device)
        self._publish(ids, torch.zeros_like(self.draft_tokens[0]), ROWS)

    def propose(self, input_batch, *args, **kwargs):
        dummy = kwargs.get("dummy_run", False) or kwargs.get("is_profile", False)
        self.pending = None
        self.req_id = None if dummy else input_batch.req_ids[0]
        self.begun.record()
        return super().propose(input_batch, *args, **kwargs)

    def sample_draft(self, hidden_states, *args, **kwargs):
        if hidden_states.shape[0] != 1:
            return super().sample_draft(hidden_states, *args, **kwargs)
        model = cast(Any, self.model)
        local = model.logits_processor(model.lm_head, hidden_states, skip_gather=True)
        records = tensor_model_parallel_all_gather(local_best(local), dim=0)
        out = torch.empty(1, dtype=torch.int64, device=records.device)
        _pick[(1,)](
            records,
            model.draft_vocab_ids,
            self.current_draft_step,
            out,
            self.logp,
            local.shape[1],
            num_warps=1,
        )
        return out

    def _multi_step_decode(
        self,
        num_reqs,
        skip_attn,
        batch_desc,
        num_tokens_across_dp,
        seq_lens_cpu_upper_bound,
        num_speculative_steps,
    ) -> None:
        if (
            self.req_id is None
            or skip_attn
            or num_reqs != 1
            or num_speculative_steps != ROWS - 1
            or batch_desc.cg_mode != CUDAGraphMode.FULL
        ):
            super()._multi_step_decode(
                num_reqs,
                skip_attn,
                batch_desc,
                num_tokens_across_dp,
                seq_lens_cpu_upper_bound,
                num_speculative_steps,
            )
            return
        self.scored.record()
        # A batch that does not come back to `finish` verifies these instead.
        self.draft_tokens[0, 1:] = 0
        self.decode_args = (batch_desc, seq_lens_cpu_upper_bound)
        self.staged_slots = torch.empty_like(self.block_tables.slot_mappings)
        self._stage(1)
        self.pending = self.req_id

    def _stage(self, step: int) -> None:
        """One captured draft step's inputs, as `_multi_step_decode` builds them.
        Its slots stay aside: the target forward maps its own into the same buffer."""
        batch_desc, seq_lens_cpu_upper_bound = self.decode_args
        self.block_tables.compute_slot_mappings(
            self.idx_mapping[:1],
            self.input_buffers.query_start_loc[:2],
            self.input_buffers.positions[:1],
            batch_desc.num_tokens,
            out=self.staged_slots,
        )
        self._build_uniform_attn_metadata(
            num_reqs=1,
            batch_desc=batch_desc,
            num_query_per_req=1,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            step=step,
        )
        self.current_draft_step.fill_(step)

    def _strong(self, weights: tuple[float, ...]) -> bool:
        self.begun.synchronize()
        while not self.scored.query():
            pass
        return strong(self.logp.view(-1).tolist(), weights)

    def finish(self, input_ids: torch.Tensor, slot: torch.Tensor, adapt: bool) -> int:
        """Run the waiting passes while the drafts are strong. Fill the window's
        draft IDs and return its rows."""
        batch_desc = self.decode_args[0]
        manager = self.decode_cudagraph_manager
        assert manager is not None
        rows = 2
        if not adapt or self._strong(AFTER_1):
            slots = self.block_tables.slot_mappings[:, :1]
            target_slots = slots.clone()
            slots.copy_(self.staged_slots[:, :1])
            manager.run_fullgraph(batch_desc)
            self.scored.record()
            self._stage(2)
            rows = 3
            if not adapt or self._strong(AFTER_2):
                slots.copy_(self.staged_slots[:, :1])
                manager.run_fullgraph(batch_desc)
                rows = 4
            slots.copy_(target_slots)
        self._publish(input_ids, slot, rows)
        return rows

    def _publish(self, input_ids: torch.Tensor, slot: torch.Tensor, rows: int) -> None:
        _publish[(1,)](
            self.draft_tokens, input_ids, slot, self.host_ids, rows - 1, num_warps=1
        )


def run_window(runner: Any, batch: Any, batch_desc: Any) -> Any:
    """`runner.cudagraph_manager.run_fullgraph(batch_desc)`, on fewer rows when the
    drafts are weak. The hidden states past those rows are stale."""
    manager, speculator = runner.cudagraph_manager, runner.speculator
    if not isinstance(speculator, AdaptRowsMTPSpeculator):
        return manager.run_fullgraph(batch_desc)
    pending, speculator.pending = speculator.pending, None
    if (
        pending is None
        or batch.req_ids != [pending]
        or batch.num_draft_tokens != ROWS - 1
        or batch_desc.uniform_token_count != ROWS
    ):
        return manager.run_fullgraph(batch_desc)
    index = batch.idx_mapping_np[0]
    sampler = runner.sampler
    rows = speculator.finish(
        batch.input_ids,
        runner.req_states.draft_tokens[index],
        adapt=envs.VLLM_ROCM_ML5_GFX1201_ADAPT_SAMPLED
        or (
            sampler.sampling_states.temperature.np[index] == 0.0
            and not sampler.needs_logits_processing[index]
        ),
    )
    if batch.has_structured_output_reqs:
        runner.draft_tokens_handler.replace(pending, speculator.host_ids.numpy())
    if rows < ROWS:
        logger.info_once("gfx1201 ML5 adaptive verify rows are live")
        for groups in runner.attn_groups:
            for group in groups:
                builder = group.get_metadata_builder(0)
                if isinstance(builder, GDNAttentionMetadataBuilder):
                    builder.spec_query_start_loc[1:] = rows
        manager.run_fullgraph(
            replace(batch_desc, num_tokens=rows, uniform_token_count=rows)
        )
        return manager.hidden_states[:ROWS]
    return manager.run_fullgraph(batch_desc)
