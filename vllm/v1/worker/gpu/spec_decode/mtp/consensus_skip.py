# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Skip the two redundant MTP decode passes on TP1 consensus hits."""

from copy import copy
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator
from vllm.v1.worker.gpu.spec_decode.mtp.suffix_speculator import (
    ConsensusMTPSpeculator,
    mtp_suffix_assist,
)

logger = init_logger(__name__)


class SkipConsensusMTPSpeculator(ConsensusMTPSpeculator):
    """Move the existing consensus lookup ahead of the first draft pass.

    Prefill still processes the verified rows and inserts their KV. Decode
    would only write speculative positions, which the next prefill rewrites
    from the verifier's inputs before reading them. Consensus is independent
    of all MTP tokens, unlike ordinary suffix assist.
    """

    def __init__(self, vllm_config, device, req_states):
        super().__init__(vllm_config, device, req_states)
        self._eligible = (
            vllm_config.parallel_config.world_size_across_dp == 1
            and self.num_speculative_steps == 3
            and not self.use_draft_logits
            and not self.enable_adaptive_verification
            and self.early_exit is None
            and vllm_config.kv_transfer_config is None
            and not vllm_config.cache_config.enable_prefix_caching
        )
        self._pending = False
        self._tail = None
        if self._eligible:
            self._proposal = torch.empty_like(self.draft_tokens[:1])
            self._host = torch.empty(
                1, dtype=torch.int64, device="cpu", pin_memory=True
            )
            self._ready = torch.cuda.Event()

    def propose(self, input_batch, *args: Any, **kwargs: Any) -> torch.Tensor:
        if (
            not self._eligible
            or self.target_temperature is None
            or input_batch.num_reqs != 1
            or input_batch.has_structured_output_reqs
            or not input_batch.decode_graph_eligible
            or input_batch.num_tokens != 4
            or kwargs.get("num_speculative_tokens", 3) != 3
            or kwargs.get("dummy_run")
            or kwargs.get("is_profile")
            or torch.cuda.is_current_stream_capturing()
        ):
            return super().propose(input_batch, *args, **kwargs)

        # The matcher writes all three tokens on a hit and none otherwise.
        # Record the copy before prefill so the host check can overlap it.
        self._proposal.fill_(-1)
        mtp_suffix_assist(
            self._proposal,
            self.req_states.all_token_ids.gpu,
            self.req_states.total_len.gpu,
            input_batch.idx_mapping[:1],
            self.target_temperature,
            kwargs["num_sampled"] if "num_sampled" in kwargs else args[4],
            consensus=True,
        )
        self._host.copy_(self._proposal[0, :1], non_blocking=True)
        self._ready.record()
        self._pending = True
        try:
            # Bypass the post-proposal lookup. It was already run above.
            MTPSpeculator.propose(self, input_batch, *args, **kwargs)
            assert self._tail is not None
            # The scheduler only consumes the draft width for unstructured
            # requests. Replace this provisional row on a miss before use.
            return self._proposal
        finally:
            self._pending = False

    def _run_multi_step_decode(self, input_batch, num_rejected, *args):
        if not self._pending:
            return super()._run_multi_step_decode(input_batch, num_rejected, *args)
        # prepare_inputs overwrites the target length buffer on the next
        # iteration. The draft decode loop only uses this field of the batch
        # on the TP1 path. Keep step-local tensors alive through resolution.
        assert self._tail is None
        previous = copy(input_batch)
        previous.seq_lens = input_batch.seq_lens.clone()
        self._tail = previous, num_rejected, args

    def resolve_consensus(self, draft_context, schedule=None, dummy_run=False):
        """Wait just before consumption, or before any change in requests."""
        if self._tail is None:
            return
        previous, rejected, args = self._tail
        if schedule is not None and not dummy_run:
            cached = schedule.scheduled_cached_reqs
            if (
                not schedule.finished_req_ids
                and not schedule.preempted_req_ids
                and not schedule.scheduled_new_reqs
                and schedule.total_num_scheduled_tokens == 4
                and cached.req_ids == previous.req_ids
                and cached.new_block_ids == [None]
            ):
                # Stable placement. Let next-step scheduling, CPU input
                # staging and the previous draft prefill overlap the copy.
                return
        self._tail = None
        self._ready.synchronize()
        if self._host[0].item() >= 0:
            logger.info_once("TP1 MTP3 consensus hit, skipped two draft passes")
            return
        with draft_context():
            super()._run_multi_step_decode(previous, rejected, *args)
            self.req_states.draft_tokens[previous.idx_mapping] = self.draft_tokens[:1]
