# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Chunk tables of a GDP prefill, from the prompt lengths that the host knows."""

import functools

import numpy as np
import torch

from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionBackend,
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata

# Each table starts where an allocation of its own could start, because Triton
# compiles a kernel again for a pointer with a smaller alignment.
_ALIGN = 512 // 4


@functools.lru_cache(maxsize=8)
def gdp_chunk_tables(
    query_lens: tuple[int, ...], updates: int, chunk_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(step_starts, chunk_indices, chunk_offsets)` as int32 tensors.

    A token is `updates` recurrence steps. `step_starts` has the first step of
    each sequence, `chunk_indices` the sequence and the position in it of each
    chunk, and `chunk_offsets` the first chunk of each sequence.

    Deriving them from the query offsets on the GPU makes the first GDP layer
    wait for the GPU, which then runs dry. This needs one copy and no wait.
    Lengths repeat between steps, so recent tables are kept. Kernels only read
    them.
    """
    steps = np.asarray(query_lens, dtype=np.int64) * updates
    counts = -(-steps // chunk_size)
    offsets = np.concatenate(([0], np.cumsum(counts)))
    sequences = np.repeat(np.arange(len(counts)), counts)
    positions = np.arange(offsets[-1]) - offsets[sequences]
    tables = [
        np.concatenate(([0], np.cumsum(steps))),
        np.stack((sequences, positions), axis=1).ravel(),
        offsets,
    ]
    starts = [0]
    for table in tables:
        starts.append(starts[-1] + -(-len(table) // _ALIGN) * _ALIGN)
    packed = np.zeros(starts[-1], dtype=np.int32)
    for start, table in zip(starts, tables):
        packed[start : start + len(table)] = table
    on_device = async_tensor_h2d(packed, device=device)
    step_starts, chunk_indices, chunk_offsets = (
        on_device[start : start + len(table)] for start, table in zip(starts, tables)
    )
    return step_starts, chunk_indices.view(-1, 2), chunk_offsets


def add_conv1d_tables(metadata: GDNAttentionMetadata, device: torch.device) -> None:
    """Add the tables that `GDPMetadataBuilder` left out of `metadata`."""
    query_lens = metadata.non_spec_query_lens_cpu
    assert query_lens is not None
    if metadata.convolve_decodes_separately:
        query_lens = query_lens[metadata.num_decodes :]
    starts = torch.tensor([0, *query_lens], dtype=torch.int32).cumsum(
        0, dtype=torch.int32
    )
    (
        metadata.nums_dict,
        metadata.batch_ptr,
        metadata.token_chunk_offset_ptr,
    ) = compute_causal_conv1d_metadata(starts, device=device)


class GDPMetadataBuilder(GDNAttentionMetadataBuilder):
    """Leaves out the prefill tables that the fused GDP prefill never reads."""

    builds_prefill_tables = False

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # The other fields are as shareable between groups as the base class's.
        self.supports_update_block_table = self.device.type == "cuda"
        self.mamba_aligned_state_indices: torch.Tensor | None = None


class GDPAttentionBackend(GDNAttentionBackend):
    @staticmethod
    def get_builder_cls() -> type[GDPMetadataBuilder]:
        return GDPMetadataBuilder
