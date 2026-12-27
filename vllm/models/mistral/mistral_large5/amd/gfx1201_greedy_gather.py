# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Greedy target logits on gfx1201 TP2 without exchanging the vocabulary.

A greedy step reads one thing from a logits row: the first index of its
maximum. The full gather sends 512 KiB of FP32 logits per row over PCIe. Send
the local winner instead, 16 bytes per row, and rebuild a row that has the same
winner: this rank's half as projected, the peer's half -inf except its winner.

The rejection kernels and `greedy_argmax` read NaN as -inf and break ties by
the lowest index. The local winner follows the same two rules, and the peer's
half keeps its place in the row, so a tie across ranks resolves the same way.

The Mistral parser puts a grammar on every chat request. Its mask is applied to
this rank's half before the winner is taken. The runner then masks the rebuilt
row again, which changes nothing: the peer's winner is a token it allowed.

Default off: VLLM_ROCM_ML5_GFX1201_GREEDY_GATHER=1.
"""

from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

import numpy as np
import torch

from vllm import envs
from vllm.distributed.communication_op import tensor_model_parallel_all_gather
from vllm.distributed.parallel_state import get_tensor_model_parallel_rank
from vllm.logger import init_logger
from vllm.models.mistral.mistral_large5.amd.gfx1201_certified import N, mask_rows
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

logger = init_logger(__name__)

# Set around the runner's sample call when only each row's argmax is used. Masks
# this rank's half of the logits in place. None: gather the vocabulary.
_mask_half: ContextVar[Callable[[torch.Tensor], None] | None] = ContextVar(
    "gfx1201_greedy_mask_half", default=None
)


def half_bitmask(bitmask: np.ndarray, rank: int) -> np.ndarray:
    """Columns of the packed grammar mask that cover one rank's vocabulary."""
    words = bitmask.shape[1] // 2
    return bitmask[:, rank * words : (rank + 1) * words]


def _eligible(runner: Any, batch: Any, grammar: Any) -> bool:
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    sampler, idx = runner.sampler, batch.idx_mapping_np
    worker = runner.prompt_logprobs_worker
    return bool(
        type(sampler) is Sampler
        and not sampler.compute_nans
        and not sampler.return_sampling_mask
        and sampler.trace_replay_state is None
        and runner.masked_token_ids is None
        and not runner.lora_config
        and (grammar is not None or not batch.has_structured_output_reqs)
        and np.all(sampler.sampling_states.temperature.np[idx] == 0)
        and not np.any(sampler.needs_logits_processing[idx])
        and sampler.get_logprobs_dims(idx) is None
        and (worker is None or not np.any(worker.uses_prompt_logprobs[idx]))
    )


def _masker(runner: Any, batch: Any, grammar: Any) -> Callable[[torch.Tensor], None]:
    if grammar is None or not grammar.structured_output_request_ids:
        return lambda local: None
    from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker

    full = runner.structured_outputs_worker
    half = getattr(runner, "_gfx1201_half_mask", None)
    if half is None:
        # Its own staging buffers: the runner's hold full-width rows.
        half = StructuredOutputsWorker(runner.vocab_size // 2, full.mask_stride)
        runner._gfx1201_half_mask = half
    bits = half_bitmask(grammar.grammar_bitmask, get_tensor_model_parallel_rank())
    ids = grammar.structured_output_request_ids
    return lambda local: half.apply_grammar_bitmask(local, batch, ids, bits)


def sample_logits(
    runner: Any, batch: Any, grammar: Any, hidden_states: torch.Tensor
) -> torch.Tensor:
    """The runner's sample projection, with the pair exchange allowed or not."""
    eligible = _eligible(runner, batch, grammar)
    if eligible:
        masked = grammar is not None
        logger.info_once("gfx1201 greedy pair exchange active, grammar=%s", masked)
    token = _mask_half.set(_masker(runner, batch, grammar) if eligible else None)
    try:
        if envs.VLLM_ROCM_GFX1201_CERTIFIED_HEAD != "off":
            from .gfx1201_certified import sample_logits as certified

            return certified(runner, batch, grammar, hidden_states)
        return runner.model_state.compute_sample_logits(hidden_states)
    finally:
        _mask_half.reset(token)


def winner_row(
    local: torch.Tensor, value: torch.Tensor, index: torch.Tensor, rank: int
) -> torch.Tensor:
    """Full-width rows from this rank's half and the peer's (value, index)."""
    rows, width = local.shape
    out = local.new_empty((rows, 2 * width))
    halves = out.split(width, dim=1)
    halves[rank].copy_(local)
    halves[1 - rank].fill_(-float("inf")).scatter_(1, index, value)
    return out


def local_winner(local: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[rows, 1] value and first index of each row's maximum, NaN as -inf."""
    index = greedy_argmax(local)[:, None]
    value = local.gather(1, index)
    return value.masked_fill(value.isnan(), -float("inf")), index


def greedy_gather(local: torch.Tensor) -> torch.Tensor | None:
    """Rows with the argmax of the gathered logits, or None if not eligible."""
    mask = _mask_half.get()
    if mask is None:
        return None
    if local.ndim != 2 or local.dtype != torch.float32 or not local.is_contiguous():
        return None
    rank = get_tensor_model_parallel_rank()
    mask(local)
    pairs = _exchange_winners(local)
    peer = pairs[1 - rank]
    value = peer[:, :1].int().view(torch.float32)
    return winner_row(local, value, peer[:, 1:], rank)


def _exchange_winners(local: torch.Tensor) -> torch.Tensor:
    value, index = local_winner(local)
    # The exchange behind VLLM_ROCM_ML5_GFX1201_FAST_GATHER moves 16-byte units.
    pair = torch.cat((value.view(torch.int32).long(), index), dim=1)
    return tensor_model_parallel_all_gather(pair, dim=0).view(2, -1, 2)


def global_winner(local: torch.Tensor) -> torch.Tensor:
    """First index of each full row's maximum, from both ranks' halves."""
    pairs = _exchange_winners(local)
    first, last = pairs[:, :, 0].int().view(torch.float32)
    # A tie keeps rank 0, whose indices are lower.
    return torch.where(last > first, pairs[1, :, 1] + local.shape[1], pairs[0, :, 1])


def accept_greedy(
    winners: torch.Tensor, drafts: torch.Tensor, starts: torch.Tensor, steps: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The greedy rule of `rejection_sample`, from each logits row's argmax.

    Request r owns rows starts[r] to starts[r + 1]. Row i verifies the draft of
    row i + 1. Accept while they are equal, then emit the argmax. A placeholder
    draft is -1 and never equal. Entries past the count are not outputs. Returns
    int64 tokens and int32 counts, as the kernel does.
    """
    last = winners.shape[0] - 1
    row = starts[:-1, None] + torch.arange(steps, device=starts.device)
    sampled = winners[row.clamp(max=last)]
    follows = row + 1 < starts[1:, None]
    match = (drafts[(row + 1).clamp(max=last)] == sampled) & follows
    count = match.int().cumprod(dim=1).sum(dim=1, dtype=torch.int32) + 1
    return sampled, count


def verify(runner: Any, batch: Any, grammar: Any, hidden_states: torch.Tensor) -> Any:
    """The whole sample call of an all-greedy speculative step, or None."""
    from vllm.models.mistral.mistral_large5.amd import rdna_decode
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
        RejectionSampler,
        gather_draft_sampled,
    )

    rejection = runner.rejection_sampler
    if (
        type(rejection) is not RejectionSampler
        or batch.num_reqs == 0
        or batch.num_draft_tokens == 0
        or rejection.synthetic_conditional_rates is not None
        or rejection.use_block_verification
        or rejection.fly_window_size
        or rejection.watermark_key is not None
        or rejection.enable_adaptive_verification
        or runner.draft_early_exit is not None
        or runner.speculator.draft_logits is not None
        or envs.VLLM_ROCM_GFX1201_CERTIFIED_HEAD != "off"
        or not rdna_decode.GFX1201
        or not _eligible(runner, batch, grammar)
    ):
        return None
    model = runner.get_model()
    model = getattr(model, "language_model", model)
    processor, head = model.logits_processor, model.lm_head
    if (
        head.tp_size != 2
        or processor.soft_cap is not None
        or processor.scale != 1.0
        or processor.org_vocab_size != runner.vocab_size
    ):
        return None
    rows = runner.model_state.select_sample_hidden_states(hidden_states, batch)
    local = processor(head, rows, skip_gather=True)
    if local.dtype != torch.float32 or 2 * local.shape[-1] != runner.vocab_size:
        return None
    logger.info_once(
        "gfx1201 greedy verify from winners active, grammar=%s", grammar is not None
    )
    _masker(runner, batch, grammar)(local)
    prefill_len = runner.sampler.req_states.prefill_len.gpu
    drafts, _ = gather_draft_sampled(
        batch.input_ids,
        batch.positions,
        batch.logits_indices,
        batch.expanded_idx_mapping,
        batch.expanded_local_pos,
        prefill_len,
    )
    sampled, count = accept_greedy(
        global_winner(local),
        drafts,
        batch.cu_num_logits,
        rejection.num_speculative_steps + 1,
    )
    count, rejected = get_num_sampled_and_rejected(
        count, batch.seq_lens, batch.cu_num_logits, batch.idx_mapping, prefill_len
    )
    return SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=count,
        num_rejected=rejected,
    )


def warm_up(device: torch.device) -> None:
    """Compile the eager kernels of a c1 sample call, which no capture runs."""
    local = torch.zeros((4, N), device=device)
    mask_rows(local, torch.zeros((4, N // 32), device=device, dtype=torch.int32))
    local_winner(local)
