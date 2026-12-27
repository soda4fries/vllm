# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive verify rows for one greedy MTP3 request on gfx1151 (experimental).

The first draft pass runs as usual. The other two are staged and wait until the
runner has queued everything else for the next target forward. Then the host reads
the scores of the last draft, and either runs one more pass or stops. The target
verifies only the drafts that were made, on the graph of that many rows.

A skipped draft is -1, the usual mark of an empty draft slot: the released
verifier rejects it, and the scheduler and the metrics ignore it. So this only
changes what is proposed.

With RUNNER_UP the last row may instead hold the second-best pick of an earlier
draft (see runner_up). The released verifier follows the chain and sees -1 there.
"""

import functools
import math
from dataclasses import replace
from typing import Any, NamedTuple, cast

import torch

from vllm import envs
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.models.mistral.mistral_large5.amd import runner_up
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

logger = init_logger(__name__)
ROWS = 4


class Option(NamedTuple):
    """What to do after a draft: one more pass, or a last row with the runner-up of
    draft `runner`. Logistic fit on 26 archived trajectories: the chance that it
    adds a token, from the log-probabilities of the best and second pick of each
    draft so far. `limit` is its price at the tier's rate."""

    runner: int | None
    limit: float
    weights: tuple[float, ...]


GO_1 = (-0.3497, 1.6356, -0.1351)
GO_2 = (-0.9221, 1.3379, -0.069, 1.5051, -0.089)
RUNNER_1 = (0.1241, 0.2491, 0.7821)
RUNNER_1_LATE = (-0.1414, 0.2841, 0.7899, -0.2755, -0.0452)
RUNNER_2 = (0.1107, 0.9783, -0.0104, 0.4514, 0.8085)


def rule(mixed: bool, runner_ups: bool) -> tuple[list[Option], list[Option]]:
    """The options after draft 1 and after draft 2."""
    if not runner_ups:
        go_1, go_2 = (0.30, 0.38) if mixed else (0.18, 0.14)
        return [Option(None, go_1, GO_1)], [Option(None, go_2, GO_2)]
    go_1, go_2, late, first, second = (
        (0.23, 0.33, 0.25, 0.17, 0.17) if mixed else (0.09, 0.27, 0.17, 0.17, 0.09)
    )
    return (
        [Option(None, go_1, GO_1), Option(0, first, RUNNER_1)],
        [
            Option(None, go_2, GO_2),
            Option(0, late, RUNNER_1_LATE),
            Option(1, second, RUNNER_2),
        ],
    )


def choose(logp: list[float], options: list[Option]) -> Option | None:
    """The best option above its price, or None to stop."""

    def margin(option: Option) -> float:
        bias, *weights = option.weights
        z = bias + sum(w * x for w, x in zip(weights, logp))
        return 1 / (1 + math.exp(-z)) - option.limit

    best = max(options, key=margin)
    return best if margin(best) > 0 else None


def validate(vllm_config: VllmConfig) -> None:
    spec = vllm_config.speculative_config
    assert spec is not None
    if (
        not envs.VLLM_ROCM_ML5_DRAFT_SHORTLIST
        or spec.rejection_sample_method not in ("standard", "synthetic")
        or spec.draft_sample_method == "probabilistic"
        or spec.enable_adaptive_verification
        or spec.uses_dynamic_speculative_decoding()
        or vllm_config.parallel_config.world_size_across_dp != 1
        or vllm_config.lora_config is not None
        or vllm_config.cache_config.enable_prefix_caching
    ):
        raise ValueError(
            "VLLM_ROCM_ML5_GFX1151_ADAPT_ROWS needs TP1 greedy MTP3 with the draft "
            "shortlist, and no prefix cache or LoRA"
        )
    if (
        envs.VLLM_ROCM_ML5_GFX1151_RUNNER_UP
        and vllm_config.cache_config.cache_dtype != "fp8_ds_mla"
    ):
        raise ValueError("VLLM_ROCM_ML5_GFX1151_RUNNER_UP needs the FP8 KV cache")


def plain_greedy(sampler: Any, slot: Any) -> bool:
    """A request whose tokens are the target's argmax and nothing else is asked."""
    return bool(
        sampler.sampling_states.temperature.np[slot] == 0.0
        and not sampler.needs_logits_processing[slot]
        and sampler.get_logprobs_dims(slot) is None
        and not sampler.return_sampling_mask
        and not sampler.compute_nans
        and sampler.trace_replay_state is None
    )


@triton.jit
def _pick(Values, Index, Vocab, Step, Out, RunnerUp, LogP, PARTS: tl.constexpr):
    """The two best draft IDs, and their log-probabilities for the host. Ties keep
    the first row, as in greedy_argmax."""
    part = tl.arange(0, PARTS)
    top = tl.load(Values + part * 3)
    p = tl.argmax(top, axis=0)
    best = tl.max(top, axis=0)
    rest = tl.where(part == p, tl.load(Values + part * 3 + 1), top)
    q = tl.argmax(rest, axis=0)
    mass = tl.sum(tl.exp(top - best) * tl.load(Values + part * 3 + 2), axis=0)
    total = tl.log(mass)
    tl.store(Out, tl.load(Vocab + tl.load(Index + p * 2)))
    step = tl.load(Step)
    second = tl.load(Index + q * 2 + (q == p).to(tl.int32))
    tl.store(RunnerUp + step, tl.load(Vocab + second))
    logp = LogP + step * 2
    tl.store(logp, -total)
    tl.store(logp + 1, tl.max(rest, axis=0) - best - total)


@triton.jit(do_not_specialize=["drafts", "runner"])
def _publish(Drafts, RunnerUp, InputIds, Slots, HostIds, Hidden, drafts, runner):
    """The window's drafts, -1 past the first `drafts`. With `runner` >= 0 the next
    row holds the runner-up of that draft. The host gets it apart from the chain."""
    k = tl.arange(0, 4)
    mask = k < 3
    ids = tl.where(k < drafts, tl.load(Drafts + k, mask, 0), -1)
    tl.store(HostIds + k, ids, mask)
    if runner >= 0:
        second = tl.load(RunnerUp + runner)
        tl.store(HostIds + 3, second)
        ids = tl.where(k == drafts, second, ids)
        tl.store(Hidden, drafts - runner)
    tl.store(InputIds + 1 + k, ids, mask)
    tl.store(Slots + k, ids, mask)


class AdaptRowsMTPSpeculator(MTPSpeculator):
    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        super().__init__(vllm_config, device)
        validate(vllm_config)
        self.logp = torch.zeros((ROWS - 1, 2), dtype=torch.float32, pin_memory=True)
        self.runner_ups = torch.zeros(ROWS - 1, dtype=torch.int64, device=device)
        # The chain, then the runner-up.
        self.host_ids = torch.zeros(ROWS, dtype=torch.int64, pin_memory=True)
        extra = vllm_config.additional_config
        dense = extra.get("ml5_dense", {}) if isinstance(extra, dict) else {}
        mixed = dense.get("tier") == "dense_mxfp4_mixed"
        self.rule = rule(mixed, envs.VLLM_ROCM_ML5_GFX1151_RUNNER_UP)
        # Before the first pass (sleep until then), and after the newest one (spin).
        self.begun, self.scored = torch.Event(blocking=True), torch.Event()
        # The request whose passes 2 and 3 are waiting.
        self.pending: str | None = None
        self.req_id: str | None = None
        # Rows of the window in flight that the target ran.
        self.live_rows = ROWS
        self.staged_slots: torch.Tensor | None = None

    def capture(self) -> None:
        super().capture()
        ids = torch.zeros(ROWS, dtype=torch.int32, device=self.device)
        self._publish(ids, torch.zeros_like(self.draft_tokens[0]), ROWS - 1, None)
        if envs.VLLM_ROCM_ML5_GFX1151_RUNNER_UP:
            windows().warm(self.vocab_size)

    def propose(
        self,
        input_batch,
        attn_metadata,
        slot_mappings,
        last_hidden_states,
        *args,
        **kwargs,
    ):
        dummy = kwargs.get("dummy_run", False) or kwargs.get("is_profile", False)
        self.pending = None
        self.req_id = None if dummy else input_batch.req_ids[0]
        if windows().live is not None:
            windows().commit(input_batch.input_ids, attn_metadata, last_hidden_states)
        self.begun.record()
        return super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            *args,
            **kwargs,
        )

    def sample_draft(self, hidden_states, *args, **kwargs):
        from vllm.model_executor.kernels.linear.mixed_precision import (
            rdna_int4_shortlist_gfx1151 as shortlist,
        )

        model = cast(Any, self.model)
        vocab = model.draft_vocab_ids
        parts = shortlist.top2_parts(model.lm_head, hidden_states, vocab)
        if parts is None:
            return super().sample_draft(hidden_states, *args, **kwargs)
        values, index = parts
        out = torch.empty(1, dtype=torch.int64, device=values.device)
        _pick[(1,)](
            values,
            index,
            vocab,
            self.current_draft_step,
            out,
            self.runner_ups,
            self.logp,
            PARTS=values.shape[0],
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
        if self.staged_slots is None:
            # The shape of the shared buffer, so the same compiled kernel fills it.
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

    def _choose(self, options: list[Option]) -> Option | None:
        self.begun.synchronize()
        while not self.scored.query():
            pass
        return choose(self.logp.view(-1).tolist(), options)

    def finish(
        self, input_ids: torch.Tensor, slot: torch.Tensor, adapt: bool
    ) -> tuple[int, int | None]:
        """Run the waiting passes while they pay. Fill the window's draft IDs, and
        return its rows and whose runner-up the last one holds."""
        batch_desc = self.decode_args[0]
        manager = self.decode_cudagraph_manager
        assert manager is not None and self.staged_slots is not None
        staged = self.staged_slots[:, :1]
        go = Option(None, 0.0, ())
        drafts = 1
        pick = self._choose(self.rule[0]) if adapt else go
        if pick is not None and pick.runner is None:
            slots = self.block_tables.slot_mappings[:, :1]
            target_slots = slots.clone()
            slots.copy_(staged)
            manager.run_fullgraph(batch_desc)
            self.scored.record()
            self._stage(2)
            drafts = 2
            pick = self._choose(self.rule[1]) if adapt else go
            if pick is not None and pick.runner is None:
                slots.copy_(staged)
                manager.run_fullgraph(batch_desc)
                drafts, pick = 3, None
            slots.copy_(target_slots)
        runner = None if pick is None else pick.runner
        self._publish(input_ids, slot, drafts, runner)
        return 1 + drafts + (runner is not None), runner

    def _publish(
        self,
        input_ids: torch.Tensor,
        slot: torch.Tensor,
        drafts: int,
        runner: int | None,
    ) -> None:
        _publish[(1,)](
            self.draft_tokens,
            self.runner_ups,
            input_ids,
            slot,
            self.host_ids,
            runner_up.hidden(),
            drafts,
            -1 if runner is None else runner,
            num_warps=1,
        )


def run_window(model_runner: Any, batch: Any, batch_desc: Any) -> Any:
    """`model_runner.cudagraph_manager.run_fullgraph(batch_desc)`, on fewer rows when
    the drafts are weak. The hidden states past those rows are stale."""
    manager, speculator = model_runner.cudagraph_manager, model_runner.speculator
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
    slots = batch.idx_mapping_np
    rows, runner = speculator.finish(
        batch.input_ids,
        model_runner.req_states.draft_tokens[slots[0]],
        adapt=plain_greedy(model_runner.sampler, slots),
    )
    last = rows - 1
    speculator.live_rows = rows
    if batch.has_structured_output_reqs:
        ids = speculator.host_ids.numpy()
        model_runner.draft_tokens_handler.replace(
            pending, ids[:3], None if runner is None else (last, runner, ids[3:])
        )
    if rows < ROWS:
        logger.info_once("gfx1151 ML5 adaptive verify rows are live")
        for groups in model_runner.attn_groups:
            for group in groups:
                builder = group.get_metadata_builder(0)
                if isinstance(builder, GDNAttentionMetadataBuilder):
                    builder.spec_query_start_loc[1:] = rows
    manager.run_fullgraph(
        replace(batch_desc, num_tokens=rows, uniform_token_count=rows)
    )
    if runner is not None:
        logger.info_once("gfx1151 ML5 runner-up rows are live")
        windows().live = (last, runner)
        windows().token.copy_(batch.input_ids[last])
        # For the released verifier, the chain ended before this row.
        batch.input_ids[last:rows].fill_(-1)
    return manager.hidden_states[:ROWS]


def take_live_rows(speculator: Any) -> int:
    """The rows worth sampling, once per window."""
    if not isinstance(speculator, AdaptRowsMTPSpeculator):
        return ROWS
    rows, speculator.live_rows = speculator.live_rows, ROWS
    return rows


class RunnerUpWindows:
    """The runner-up row of the window in flight, from its forward to the commit."""

    def __init__(self) -> None:
        # (its row, its parent row), or None for a plain chain.
        self.live: tuple[int, int] | None = None
        self.token = torch.zeros((), dtype=torch.int64, device="cuda")
        # Where the row belongs in the sequence, -1 if the target did not pick it.
        self.place = torch.full((1,), -1, dtype=torch.int32, device="cuda")
        self.rows = torch.arange(ROWS, device="cuda")
        self.layers: dict[str, Any] = {}
        # The GDP layers keep one state and a log (see rdna_gdp_statelog).
        self.log = False
        self.tables: tuple[torch.Tensor, torch.Tensor, int] | None = None

    def extend(self, output: Any, logits: torch.Tensor) -> None:
        assert self.live is not None
        last, parent = self.live
        runner_up._extend[(1,)](
            output.sampled_token_ids,
            output.num_sampled,
            output.num_rejected,
            self.token,
            greedy_argmax(logits[last : last + 1]),
            self.place,
            parent,
            num_warps=1,
        )

    def commit(
        self, input_ids: torch.Tensor, metadata: dict[str, Any], hidden: torch.Tensor
    ) -> None:
        """Before drafting: what the runner-up's row wrote moves to its place, so the
        drafter and the next window see a plain sequence."""
        assert self.live is not None
        (last, _), self.live = self.live, None
        runner_up.hidden().zero_()
        input_ids[last] = self.token
        if self.tables is None:
            self.tables = self._addresses(input_ids, metadata, hidden)
        rows, states, words = self.tables
        runner_up._commit_rows[(rows.shape[0],)](
            self.place, rows, last, BLOCK=256, num_warps=2
        )
        runner_up.commit_states(self.place, states, last, words, self.log)

    def _addresses(
        self, input_ids: torch.Tensor, metadata: dict[str, Any], hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Where rows live. The captured graphs rely on the same fixed addresses."""
        from vllm.models.mistral.mistral_large5.amd.gdp import MistralGDPAttention
        from vllm.models.mistral.mistral_large5.amd.indexer import MistralIndexerCache
        from vllm.models.mistral.mistral_large5.amd.sparse_mqa import SparseMQAImpl

        rows, states, words = [], [], 0
        for tensor in (hidden, input_ids):
            step = tensor.stride(0) * tensor.element_size()
            width = tensor[0].numel() * tensor.element_size()
            slots = self.rows.data_ptr()
            rows.append((tensor.data_ptr(), 0, step, 1 << 30, width // 4, slots))
        for name, layer in self.layers.items():
            if (md := metadata.get(name)) is None:
                continue
            cache = layer.kv_cache
            if isinstance(layer, MistralGDPAttention):
                conv, state = cache
                slots = md.spec_state_indices_tensor
                assert conv.dtype == torch.bfloat16 and slots.dtype == torch.int32
                assert conv.shape[1:] == (6, conv.stride(1))
                assert state.dtype == torch.float32 and state.stride(1) == 64 * 128
                if self.log:
                    state = layer.state_mode
                words = conv.shape[2] // 2
                conv_at = (conv.data_ptr(), conv.stride(0) // 2)
                state_at = (state.data_ptr(), state.stride(0))
                states.append((*conv_at, *state_at, slots.data_ptr()))
            elif isinstance(layer, MistralIndexerCache):
                rows.append(runner_up.paged_entry(cache, md.slot_mapping, 0, 128))
                scales = cache.shape[1] * 128
                rows.append(runner_up.paged_entry(cache, md.slot_mapping, scales, 4))
            elif isinstance(getattr(layer, "impl", None), SparseMQAImpl):
                rows.append(runner_up.paged_entry(cache[:, 0], md.slot_mapping))
        table = [async_tensor_h2d(x, "cuda", torch.int64) for x in (rows, states)]
        return table[0], table[1], words

    def warm(self, vocab_size: int) -> None:
        """Compile what runs between the captured graphs."""
        ids = torch.zeros((1, ROWS), dtype=torch.int64, device="cuda")
        count = torch.ones(1, dtype=torch.int32, device="cuda")
        logits = torch.zeros((1, vocab_size), device="cuda")
        table = torch.zeros((1, 6), dtype=torch.int64, device="cuda")
        runner_up._extend[(1,)](
            ids, count, count, self.token - 1, greedy_argmax(logits), self.place, 0,
            num_warps=1,
        )  # fmt: skip
        self.place.fill_(-1)
        runner_up._commit_rows[(1,)](self.place, table, 2, BLOCK=256, num_warps=2)
        runner_up.commit_states(self.place, table, 2, 8448, self.log)


@functools.cache
def windows() -> RunnerUpWindows:
    return RunnerUpWindows()


class RunnerUpRejectionSampler(RejectionSampler):
    def __call__(self, logits, *args, **kwargs):
        output = super().__call__(logits, *args, **kwargs)
        if windows().live is not None:
            if self.synthetic_conditional_rates is None:
                windows().extend(output, logits)
            else:
                windows().place.fill_(-1)
        return output


class RunnerUpModelState(MambaHybridModelState):
    def initialize_kv_cache(self, *args, **kwargs) -> None:
        super().initialize_kv_cache(*args, **kwargs)
        layers = self.vllm_config.compilation_config.static_forward_context
        windows().tables = None
        windows().layers = {
            name: layer
            for name, layer in layers.items()
            if not getattr(layer, "is_draft_layer", False)
        }
        windows().log = any(
            getattr(layer, "use_state_log", False) for layer in layers.values()
        )

    def custom_sampler(self, sampler: Any) -> tuple[Any, Any] | None:
        spec = self.vllm_config.speculative_config
        if spec is None or not envs.VLLM_ROCM_ML5_GFX1151_ADAPT_ROWS:
            return None
        return sampler, RunnerUpRejectionSampler(sampler, spec, self.device)
