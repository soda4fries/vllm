# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host side of the gfx1151 four-row draft tree (see tree4.py).

One window, in stream order:

1. Draft passes 1 and 2 run. The second one picks the row-4 mode on the GPU.
2. The inputs of pass 3 are staged, and the runner prepares the next target
   forward. All of that is queued before the host looks at the mode.
3. `begin_window`, right before the target forward, waits for the mode. Mode 0
   replays draft pass 3. Modes 1 and 2 skip it: row 4 already holds a runner-up.
4. The target graph runs. `TreeRejectionSampler` follows the matching path.
5. `commit` moves an accepted runner-up to its place in the sequence. The
   recurrent and convolution states stay put: the next window reads them there.

Any other forward first settles those states and clears the mode, so only tree
windows ever see them.
"""

import functools
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import torch

from vllm import envs
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.models.mistral.mistral_large5.amd import tree4
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
from vllm.v1.worker.gpu.states import RequestState

logger = init_logger(__name__)


class TreeWindows:
    """Decides which forwards are tree windows and keeps their state clean."""

    def __init__(self) -> None:
        self.state = tree4.window_state()
        self.top2 = tree4.DraftTop2()
        self.commit_row = torch.full((1,), -1, dtype=torch.int32, device="cuda")
        self.rows = torch.arange(tree4.ROWS, device="cuda")
        self.sampler: Sampler | None = None
        self.argmax_verify = False
        # Request whose drafts wait for a mode, and how to run its third pass.
        self.pending: tuple[str, Callable[[], None]] | None = None
        self.passes = [torch.Event(blocking=True), torch.Event()]
        # Whether the last forward was a tree window that is not committed yet.
        self.live = False
        # Whether `state` may be nonzero, and whose recurrent state it describes.
        self.dirty = False
        self.owner: str | None = None
        self._table: tuple[tuple[int, ...], torch.Tensor] | None = None
        self._slots: list[tuple[Any, torch.Tensor]] = []
        self._targets: tuple[list[Any], list[Any]] = ([], [])
        self.counts = np.zeros(3, dtype=np.int64)

    # Which requests can use tree windows.

    def eligible(self, batch: InputBatch) -> bool:
        """One plain greedy request: verification is an argmax match."""
        sampler = self.sampler
        if (
            sampler is None
            or not self.argmax_verify
            or batch.num_reqs != 1
            or batch.has_structured_output_reqs
        ):
            return False
        slots = batch.idx_mapping_np
        return (
            bool(np.all(sampler.sampling_states.temperature.np[slots] == 0.0))
            and not np.any(sampler.needs_logits_processing[slots])
            and sampler.get_logprobs_dims(slots) is None
            and not sampler.return_sampling_mask
            and not sampler.compute_nans
            and sampler.trace_replay_state is None
        )

    # Before the target forward.

    def wait_mode(self) -> int:
        """Sleep until pass 1 is done, then spin through the short pass 2."""
        self.passes[0].synchronize()
        while not self.passes[1].query():
            pass
        return int(self.top2.host_mode[0])

    def begin_window(self, batch: InputBatch, req_states: RequestState) -> None:
        pending, self.pending = self.pending, None
        if pending is not None:
            mode = self.wait_mode()
            req_id, third_pass = pending
            if (
                batch.num_reqs == 1
                and batch.num_tokens == tree4.ROWS
                and batch.num_draft_tokens == tree4.ROWS - 1
                and not batch.has_prefill
                and batch.req_ids[0] == req_id
            ):
                if mode == 0:
                    third_pass()
                self.counts[mode] += 1
                self.live = True
                logger.info_once("gfx1151 ML5 four-row draft tree is live")
                return
        self.settle(req_states)

    def settle(self, req_states: RequestState) -> None:
        """Rare: hand the states over to kernels that know no tree. Reads two
        device scalars, so only the first forward after a tree window syncs."""
        if not self.dirty:
            return
        owner, self.owner, self.dirty = self.owner, None, False
        slot = None if owner is None else req_states.req_id_to_index.get(owner)
        if slot is not None and int(self.state[1]):
            accepted = int(self.accepted[slot])
            for layer, table in self._slots:
                blocks = table[slot, : tree4.ROWS].tolist()
                conv, ssm = layer._conv_state_and_weight()[0], layer.kv_cache[1]
                conv[blocks[0], :, accepted + 1] = conv[blocks[0], :, 5]
                ssm[blocks[accepted - 1]] = ssm[blocks[3]]
        self.state.zero_()

    # After the target forward.

    def verify(self, logits: torch.Tensor, batch: InputBatch) -> SamplerOutput:
        self.owner = batch.req_ids[0]
        sampled, num_sampled, num_rejected = tree4.accept(
            greedy_argmax(logits), batch.input_ids, self.state, self.commit_row
        )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )

    def commit(
        self, hidden: torch.Tensor, input_ids: torch.Tensor, metadata: dict[str, Any]
    ) -> None:
        """Before drafting: row 3 becomes the row it stands for, so that the
        drafter and the next window see a plain sequence."""
        self.live = False
        entries = []
        for tensor in (hidden, input_ids):
            width = tensor[0].numel() * tensor.element_size()
            base, step = tensor.data_ptr(), tensor.stride(0) * tensor.element_size()
            entries.append((base, 0, step, 1 << 30, width // 4, self.rows.data_ptr()))
        attns, indexers = self._targets
        for attn in attns:
            slots = metadata[attn.layer_name].slot_mapping
            entries.append(tree4.paged_entry(attn.kv_cache[:, 0], slots))
        for cache in indexers:
            slots, keys = metadata[cache.prefix].slot_mapping, cache.kv_cache
            entries.append(tree4.paged_entry(keys, slots, 0, 128))
            scales = keys.shape[1] * 128
            entries.append(tree4.paged_entry(keys, slots, scales, 4))
        key = tuple(x for entry in entries for x in entry)
        if self._table is None or self._table[0] != key:
            table = torch.tensor(entries, dtype=torch.int64, device="cuda")
            self._table = (key, table)
        tree4.commit_rows(self.commit_row, self._table[1])

    def warm(self, vocab_size: int) -> None:
        """Compile the kernels that run between the captured graphs."""
        logits = torch.zeros((tree4.ROWS, vocab_size), device="cuda")
        ids = torch.zeros(tree4.ROWS, dtype=torch.int32, device="cuda")
        tree4.accept(greedy_argmax(logits), ids, self.state, self.commit_row)
        self.commit_row.fill_(-1)
        table = torch.zeros((1, 6), dtype=torch.int64, device="cuda")
        tree4.commit_rows(self.commit_row, table)
        self.state.zero_()

    def bind(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        block_tables: BlockTables,
        accepted: torch.Tensor,
    ) -> None:
        from vllm.models.mistral.mistral_large5.amd.gdp import MistralGDPAttention
        from vllm.models.mistral.mistral_large5.amd.indexer import MistralIndexerCache
        from vllm.models.mistral.mistral_large5.amd.sparse_mqa import SparseMQAImpl

        layers = vllm_config.compilation_config.static_forward_context
        self.accepted = accepted
        self._table, self._slots, self._targets = None, [], ([], [])
        for index, group in enumerate(kv_cache_config.kv_cache_groups):
            for name in group.layer_names:
                layer = layers[name]
                if getattr(layer, "is_draft_layer", False):
                    continue
                if isinstance(layer, MistralGDPAttention):
                    self._slots.append((layer, block_tables.block_tables[index].gpu))
                elif isinstance(layer, MistralIndexerCache):
                    self._targets[1].append(layer)
                elif isinstance(getattr(layer, "impl", None), SparseMQAImpl):
                    self._targets[0].append(layer)


@functools.cache
def windows() -> TreeWindows:
    return TreeWindows()


class TreeRejectionSampler(RejectionSampler):
    def __call__(self, logits, input_batch, draft_logits=None, num_drafts=None):
        tree = windows()
        if tree.live:
            return tree.verify(logits, input_batch)
        return super().__call__(logits, input_batch, draft_logits, num_drafts)


class Tree4ModelState(MambaHybridModelState):
    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        super().initialize_kv_cache(kv_cache_config, block_tables)
        windows().bind(
            self.vllm_config,
            kv_cache_config,
            block_tables,
            self.num_accepted_tokens_gpu,
        )

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        inputs = super().prepare_inputs(input_batch, req_states)
        windows().begin_window(input_batch, req_states)
        return inputs

    def custom_sampler(self, sampler: Any) -> tuple[Any, Any] | None:
        spec = self.vllm_config.speculative_config
        assert spec is not None
        windows().sampler = sampler
        windows().argmax_verify = spec.rejection_sample_method == "standard"
        return sampler, TreeRejectionSampler(sampler, spec, self.device)


class Tree4MTPSpeculator(MTPSpeculator):
    """MTP3 whose third pass for a lone greedy request waits for the mode."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        super().__init__(vllm_config, device)
        self.windows = windows()
        self.defer: str | None = None

    def capture(self) -> None:
        super().capture()
        self.windows.warm(self.vocab_size)

    def propose(
        self,
        input_batch,
        attn_metadata,
        slot_mappings,
        last_hidden_states,
        *args,
        **kwargs,
    ):
        tree = self.windows
        if tree.live:
            rows = last_hidden_states[: tree4.ROWS]
            tree.commit(rows, input_batch.input_ids, attn_metadata)
        dummy = kwargs.get("dummy_run", False) or kwargs.get("is_profile", False)
        self.defer = (
            input_batch.req_ids[0] if not dummy and tree.eligible(input_batch) else None
        )
        self._next_ids = input_batch.input_ids
        return super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            *args,
            **kwargs,
        )

    def sample_draft(self, hidden_states, *args, **kwargs):
        if hidden_states.shape[0] != 1:
            return super().sample_draft(hidden_states, *args, **kwargs)
        self.windows.dirty = True
        model = cast(Any, self.model)
        parts = None
        if envs.VLLM_ROCM_ML5_DRAFT_SHORTLIST and envs.VLLM_ROCM_ML5_GFX1151_DRAFT_PASS:
            from vllm.model_executor.kernels.linear.mixed_precision import (
                rdna_int4_shortlist_gfx1151 as shortlist,
            )

            parts = shortlist.top2_parts(
                model.lm_head, hidden_states, model.draft_vocab_ids
            )
        if parts is not None:
            logger.info_once("gfx1151 draft tree picks its top two from the shortlist")
        else:
            logits = model.logits_processor(model.lm_head, hidden_states)
            parts = tree4.top2_parts(logits)
        return self.windows.top2(
            parts, model.draft_vocab_ids, self.current_draft_step, self.draft_tokens
        )

    def _run_step(
        self,
        step: int,
        num_reqs: int,
        batch_desc: Any,
        seq_lens_cpu_upper_bound: torch.Tensor,
    ) -> None:
        """Stage one captured draft step, as `_multi_step_decode` does."""
        self.block_tables.compute_slot_mappings(
            self.idx_mapping[:num_reqs],
            self.input_buffers.query_start_loc[: num_reqs + 1],
            self.input_buffers.positions[:num_reqs],
            batch_desc.num_tokens,
        )
        self._build_uniform_attn_metadata(
            num_reqs=num_reqs,
            batch_desc=batch_desc,
            num_query_per_req=1,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            step=step,
        )
        self.current_draft_step.fill_(step)

    def _multi_step_decode(
        self,
        num_reqs,
        skip_attn,
        batch_desc,
        num_tokens_across_dp,
        seq_lens_cpu_upper_bound,
        num_speculative_steps,
    ) -> None:
        tree = self.windows
        tree.dirty |= num_reqs == 1
        if (
            self.defer is None
            or skip_attn
            or num_speculative_steps != tree4.ROWS - 1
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
        manager = self.decode_cudagraph_manager
        assert manager is not None
        tree.passes[0].record()
        self._run_step(1, num_reqs, batch_desc, seq_lens_cpu_upper_bound)
        manager.run_fullgraph(batch_desc)
        tree.passes[1].record()
        self._run_step(2, num_reqs, batch_desc, seq_lens_cpu_upper_bound)
        # The target forward maps its own slots into the same buffer.
        slots = self.block_tables.slot_mappings[:, :1]
        third = slots.clone()
        ids = self._next_ids

        def third_pass() -> None:
            target = slots.clone()
            slots.copy_(third)
            manager.run_fullgraph(batch_desc)
            ids[tree4.ROWS - 1] = self.draft_tokens[0, 2]
            slots.copy_(target)

        tree.pending = (self.defer, third_pass)
