# SPDX-License-Identifier: Apache-2.0
"""Exercise the captured draft's private index slots without a GPU."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm import envs
from vllm.models.kimi_k3.common import dsa_cache as cache
from vllm.models.mistral.mistral_large5.amd import gfx950_draft_window as window


def test_pipe_requires_override(monkeypatch):
    monkeypatch.setenv("NC_A7_PIPE", "1")
    monkeypatch.delattr(
        cache.KimiK3IndexerMetadataBuilder, "update_draft_decode_metadata"
    )
    with pytest.raises(RuntimeError, match="3ad5ff970f"):
        window.enabled(NS(), "NC_A7_PIPE")


@pytest.mark.parametrize("mode", ["off", "pipe", "graph"])
def test_packed_slots(monkeypatch, mode):
    monkeypatch.setenv("NC_A7_PIPE", "1" if mode == "pipe" else "0")
    monkeypatch.setattr(envs, "VLLM_ROCM_ML5_C1_WINDOW", mode == "graph")
    cls = cache.KimiK3IndexerMetadataBuilder
    builder = object.__new__(cls)
    builder.arange_buffer = torch.arange(3)
    builder.kv_cache_spec = NS(block_size=64)
    builder.compress_ratio = builder.dcp_world_size = 1
    slots = torch.full((2,), -1, dtype=torch.int64)
    meta = NS(
        num_decode_tokens=2,
        num_decodes=2,
        num_prefills=0,
        block_table=torch.tensor([[7, 3], [5, 9]]),
        slot_mapping=slots,
        seq_lens=torch.tensor([64, 65]),
        decode=NS(
            seq_lens=torch.zeros(2, dtype=torch.int32),
            block_table=torch.zeros(2, 2, dtype=torch.int32),
            indices=None,
            per_req_decode_lens=None,
            decode_lens=torch.zeros(2, dtype=torch.int32),
        ),
    )
    calls = []

    def remap(n, rows, starts, lengths, blocks, size, compress_ratio, out):
        assert starts.tolist() == [0, 1, 2] and rows.tolist() == [0, 1]
        assert n == 2 and size == 64 and compress_ratio == 1 and out is slots
        pos = lengths - 1
        out.copy_(blocks[rows, pos // size] * size + pos % size)
        calls.append(n)

    monkeypatch.setattr(cache, "get_compressed_slot_mapping", remap)
    for expected in ([511, 576], [192, 577]):
        builder.update_draft_decode_metadata(meta)
        assert torch.equal(meta.seq_lens, meta.decode.seq_lens)
        assert slots.tolist() == ([-1, -1] if mode == "off" else expected)
        meta.seq_lens.add_(1)
    meta.num_decode_tokens = 0
    builder.update_draft_decode_metadata(meta)
    assert calls == ([] if mode == "off" else [2, 2])
