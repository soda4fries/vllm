# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serving-shaped warmup steps for Mistral 5 at one rank on gfx1151.

The gfx1151 kernels specialize on row counts that the generic warmup steps do
not reach: a single M-token prompt takes the grouped expert GEMV, M prompts the
sorted WMMA, every width its own linear and prefill kernels, and dense BF16
GEMMs split aligned and tail keys from 2048 and 4096 rows. Verification adds
its own widths: full windows, windows whose last request has no draft, and
batches without drafts. These steps compile all of them before readiness.
"""

from typing import TYPE_CHECKING

from vllm import SamplingParams
from vllm.logger import init_logger
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.worker.gpu.warmup import (
    _cap_num_warmup_reqs,
    _fixed_draft_counts,
    _num_draft_slots,
    _run_step,
    _warmup_block_counter,
    _warmup_token_ids,
    _WarmupBlockIds,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

# Prompt widths: every grouped and sorted expert width through 48 rows, the
# first sorted widths past it, and the aligned and tail keys of the dense BF16
# GEMMs through the 8192-token budget less the draft slots.
_WIDTHS = (*range(1, 50), 128, 389, 513, 2048, 2049, 4096, 4097, 8064, 8177)
# MTP1 also serves prompts beside decoding requests: (decodes, total tokens).
_MTP1_MIXED = ((1, 129), (2, 512), (15, 1025))


def _drain_steps(depth: int) -> list[list[bool]]:
    """Per-request draft flags of descending verify batches.

    MTP3 needs the four-row windows at up to four requests. MTP1 serves up to
    16 and also sees a last request without a draft.
    """
    steps = []
    for n in range(16 if depth == 1 else 4, 0, -1):
        if depth == 1:
            steps.append([True] * n)
            if n > 1:
                steps.append([True] * (n - 1) + [False])
        steps.append([False] * n)
    return steps


class _Batch:
    """Synthetic requests driven through the worker as the scheduler would."""

    def __init__(self, worker: "Worker", name: str) -> None:
        self.worker = worker
        self.runner = worker.model_runner
        self.name = name
        self.depth = self.runner.vllm_config.num_scheduled_spec_tokens
        self.groups = self.runner.kv_cache_config.kv_cache_groups
        self.block_count = _warmup_block_counter(self.runner)
        self.blocks = _WarmupBlockIds(self.runner)
        self.computed: dict[str, int] = {}
        self.held: dict[str, list[int]] = {}

    def _grow(self, req_id: str, num_tokens: int) -> list[int]:
        """Block counts that `req_id` needs to hold `num_tokens` more tokens."""
        after = self.computed.get(req_id, 0) + num_tokens
        held = self.held.get(req_id, [0] * len(self.groups))
        need = [self.block_count(after, group) for group in self.groups]
        self.held[req_id] = need
        self.computed[req_id] = after
        return [n - h for n, h in zip(need, held)]

    def fits(self, requests: dict[str, int]) -> bool:
        """Whether the KV cache holds `requests` (id -> tokens) at once."""
        totals = [0] * len(self.groups)
        for num_tokens in requests.values():
            for i, group in enumerate(self.groups):
                totals[i] += self.block_count(num_tokens, group)
        if self.blocks.num_reqs_fitting(totals) < 1:
            return False
        self.blocks.ensure(1, totals)
        return True

    def step(
        self,
        prompts: dict[str, int],
        decodes: dict[str, bool],
        prompt_logprobs: int | None = None,
    ) -> None:
        """Prefill `prompts` (id -> length) beside `decodes` (id -> has drafts)."""
        out = SchedulerOutput.make_empty()
        out.num_spec_tokens_to_schedule = self.depth
        for req_id, length in prompts.items():
            token_ids = _warmup_token_ids(self.runner, length)
            params = SamplingParams(temperature=0.0, prompt_logprobs=prompt_logprobs)
            out.scheduled_new_reqs.append(
                NewRequestData(
                    req_id=req_id,
                    prompt_token_ids=token_ids,
                    mm_features=[],
                    sampling_params=params,
                    pooling_params=None,
                    packed_block_ids=self.blocks.alloc(self._grow(req_id, length)),
                    num_computed_tokens=0,
                    lora_request=None,
                    prefill_token_ids=token_ids,
                )
            )
            out.num_scheduled_tokens[req_id] = length
        if decodes:
            cached = CachedRequestData.make_empty()
            cached.req_ids = list(decodes)
            cached.num_computed_tokens = [self.computed[r] for r in decodes]
            cached.num_output_tokens = [1] * len(decodes)
            cached.new_block_ids = []
            for req_id, drafts in decodes.items():
                num_tokens = 1 + self.depth if drafts else 1
                deltas = self._grow(req_id, num_tokens)
                cached.new_block_ids.append(
                    tuple(map(list, self.blocks.alloc(deltas))) if any(deltas) else None
                )
                out.num_scheduled_tokens[req_id] = num_tokens
                if drafts:
                    out.scheduled_spec_decode_tokens[req_id] = [0] * self.depth
            out.scheduled_cached_reqs = cached
        out.total_num_scheduled_tokens = sum(out.num_scheduled_tokens.values())
        _run_step(self.worker.execute_model, self.worker.sample_tokens, out)

    def finish(self) -> None:
        out = SchedulerOutput.make_empty()
        out.finished_req_ids = set(self.computed)
        _run_step(self.worker.execute_model, None, out)


def _run_prompts(worker: "Worker") -> int:
    runner = worker.model_runner
    depth = runner.vllm_config.num_scheduled_spec_tokens
    dql = 1 + depth
    budget = min(
        runner.max_num_tokens - _num_draft_slots(runner), runner.max_model_len - 1
    )
    if budget < max(_WIDTHS):
        raise RuntimeError("Mistral 5 gfx1151 warmup needs the 8K prefill budget")
    cases = [(0, n) for n in _WIDTHS]
    if depth == 1:
        cases += _MTP1_MIXED
    for i, (num_decodes, total) in enumerate(cases):
        batch = _Batch(worker, f"_ml5_warmup_{i}")
        decodes = [f"{batch.name}_decode_{j}_" for j in range(num_decodes)]
        prompt = f"{batch.name}_prompt_"
        prompt_len = total - num_decodes * dql
        # Decoding requests hold eight-token contexts, as short chats do.
        if num_decodes >= runner.max_num_reqs or not batch.fits(
            {**dict.fromkeys(decodes, 8 + dql), prompt: prompt_len}
        ):
            raise RuntimeError(
                f"Mistral 5 gfx1151 warmup cannot run {num_decodes}/{total}"
            )
        if decodes:
            batch.step(dict.fromkeys(decodes, 8), {})
        # With MTP1 the server returns every prompt logprob of short prompts.
        logprobs = 0 if depth == 1 and prompt_len <= 32 else None
        batch.step({prompt: prompt_len}, dict.fromkeys(decodes, True), logprobs)
        batch.finish()
    return len(cases)


def _run_drain(worker: "Worker") -> int:
    runner = worker.model_runner
    depth = runner.vllm_config.num_scheduled_spec_tokens
    dql = 1 + depth
    steps = _drain_steps(depth)
    batch = _Batch(worker, "_ml5_warmup_drain")
    # The serving batch first verifies full windows, then drains.
    num_tokens = dql + 1 + (1 + len(steps)) * dql
    per_req = [batch.block_count(num_tokens, group) for group in batch.groups]
    num_reqs = min(
        _cap_num_warmup_reqs(runner, runner.max_num_reqs, dql + 1),
        batch.blocks.num_reqs_fitting(per_req),
    )
    req_ids = [f"{batch.name}_{j}_" for j in range(num_reqs)]
    if len(steps[0]) > num_reqs or not batch.fits(dict.fromkeys(req_ids, num_tokens)):
        raise RuntimeError("Insufficient capacity for the Mistral 5 gfx1151 warmup")
    # Prompts one token longer than a verify window stay prefills.
    batch.step(dict.fromkeys(req_ids, dql + 1), {})
    batch.step({}, dict.fromkeys(req_ids, True))
    for flags in steps:
        batch.step({}, dict(zip(req_ids, flags)))
    batch.finish()
    return len(steps)


def warmup(worker: "Worker") -> None:
    """Run the gfx1151 serving shapes of a one-rank Mistral 5 server."""
    from vllm.models.mistral.mistral5.amd import mtp_exact_rdna
    from vllm.models.mistral.mistral5.amd.gdp import MistralGDPAttention
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.mla.indexer import (
        _BUILD_PREFILL_CHUNK_METADATA_KERNEL,
    )

    runner = worker.model_runner
    config = runner.vllm_config
    layers = config.compilation_config.static_forward_context.values()
    if not (
        current_platform.is_device_capability((11, 5))
        and config.parallel_config.world_size_across_dp == 1
        and config.num_scheduled_spec_tokens in (0, 1, 3)
        and not runner.is_pooling_model
        and any(isinstance(layer, MistralGDPAttention) for layer in layers)
    ):
        return
    # Leading decodes can shift the int32 sequence lengths off a 16-byte
    # boundary, a key that single prompts miss.
    _BUILD_PREFILL_CHUNK_METADATA_KERNEL.warmup(config)
    runner.kv_connector.set_disabled(True)
    try:
        with _fixed_draft_counts(runner):
            drain = 0
            if config.num_scheduled_spec_tokens:
                mtp_exact_rdna.warmup(runner.device)
                drain = _run_drain(worker)
            prompts = _run_prompts(worker)
    finally:
        runner.kv_connector.set_disabled(False)
    logger.info("Warmed %d gfx1151 prompt shapes and %d verify batches", prompts, drain)
