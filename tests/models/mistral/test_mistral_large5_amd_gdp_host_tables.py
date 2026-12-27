# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Chunk tables of GDP prefills that the host builds without waiting for the GPU."""

import random
from dataclasses import fields
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.models.mistral.mistral_large5.amd import gdp, rdna_decode
from vllm.models.mistral.mistral_large5.amd.gdp_host_tables import (
    GDPAttentionBackend,
    GDPMetadataBuilder,
    add_conv1d_tables,
    gdp_chunk_tables,
)
from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_offsets
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends import gdn_attn

CPU = torch.device("cpu")
CHUNK, UPDATES = 64, 3
UNREAD = {
    *("nums_dict", "batch_ptr", "token_chunk_offset_ptr"),
    *("chunk_indices", "chunk_offsets"),
}


def released_tables(lengths):
    starts = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    step_starts, chunk_indices = gdp._prefill_chunks(starts, UPDATES)
    offsets = prepare_chunk_offsets(step_starts, CHUNK).to(torch.int32)
    return step_starts, chunk_indices, offsets


def assert_same_tables(lengths):
    tables = gdp_chunk_tables(tuple(lengths), UPDATES, CHUNK, CPU)
    for new, old in zip(tables, released_tables(lengths), strict=True):
        assert new.dtype == old.dtype == torch.int32
        assert new.shape == old.shape and torch.equal(new, old)
        assert new.is_contiguous()
        assert new.storage_offset() * 4 % 512 == 0


def test_single_prompts():
    for length in [*range(1, 1400), 4095, 4096, 8191, 8192, 8193, 16383, 16384]:
        assert_same_tables([length])


def test_random_batches():
    rng = random.Random(0)
    for _ in range(1500):
        limit = rng.choice((3, 70, 1100, 9000))
        lengths = [rng.randint(1, limit) for _ in range(rng.randint(1, 24))]
        if rng.random() < 0.3:
            lengths[rng.randrange(len(lengths))] = 0
        assert_same_tables(lengths)


@pytest.mark.parametrize("switch", ["0", "1"])
@pytest.mark.parametrize("lengths", [[8192], [300, 0], [300, 1, 700], [256, 40, 0, 0]])
def test_kernels_get_the_same_tables(monkeypatch, switch, lengths):
    num_prefills = sum(length > 0 for length in lengths)
    tokens = sum(lengths)
    starts = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    metadata = NS(
        prefill_state_indices=torch.arange(len(lengths)),
        prefill_query_start_loc=starts,
        prefill_has_initial_state=torch.zeros(len(lengths), dtype=torch.bool),
        non_spec_query_lens_cpu=lengths,
        num_prefills=num_prefills,
        num_prefill_tokens=tokens,
    )
    layer = NS(
        kv_cache=(None, None),
        local_v_heads=24,
        num_householder=UPDATES,
        _gates=lambda x: (None, None),
    )
    seen = []
    monkeypatch.setenv("VLLM_ROCM_ML5_GFX950_GDP_PREFILL", "1")
    monkeypatch.setenv("VLLM_ROCM_ML5_HOST_GDP_TABLES", switch)
    monkeypatch.setattr(rdna_decode, "GFX950", True)
    monkeypatch.setattr(rdna_decode, "INVARIANT", False)
    monkeypatch.setattr(
        gdp,
        "_gfx950_flydsl_fused",
        lambda: (lambda *args: seen.append(args[-3:]), lambda *args, **kwargs: True),
    )
    if switch == "1":
        monkeypatch.setattr(gdp, "_prefill_chunks", None)
    x = torch.zeros(tokens, 1)
    gdp.MistralGDPAttention._prefill_fused(layer, metadata, x, x, x, None, None)
    monkeypatch.undo()
    for new, old in zip(seen[0], released_tables(lengths[:num_prefills]), strict=True):
        assert new.dtype == old.dtype and torch.equal(new, old)


def make_builder(cls, num_spec):
    builder = object.__new__(cls)
    builder.kv_cache_spec = NS(block_size=16)
    builder.vllm_config = NS(cache_config=NS(enable_prefix_caching=False))
    builder.num_speculative_blocks = num_spec
    builder.num_spec = num_spec
    builder.use_spec_decode = num_spec > 0
    builder.use_replayssm = builder.use_full_cuda_graph = False
    builder._adaptive_verification = False
    builder.gdn_prefill_backend = "triton"
    builder.plan_flashinfer_kda_checkpoints = builder.plan_flashinfer_checkpoints = (
        False
    )
    builder.checkpoint_builder = NS(build=lambda m, rows: None)
    return builder


@pytest.mark.parametrize(
    "seq_lens,query_lens,drafts",
    [
        ([8192], [8192], [-1]),
        ([20000], [3616], [-1]),
        ([300, 700], [300, 700], [-1, -1]),
        ([500, 8192], [4, 8192], [3, -1]),
        ([500, 90], [4, 4], [3, 3]),
        ([500, 1], [1, 1], None),
        ([500, 90], [1, 90], None),
    ],
)
def test_only_unread_metadata_is_left_out(monkeypatch, seq_lens, query_lens, drafts):
    monkeypatch.setattr(
        gdn_attn, "current_platform", NS(is_rocm=lambda: True), raising=True
    )
    num_reqs = len(seq_lens)
    starts = torch.tensor([0, *query_lens], dtype=torch.int32).cumsum(
        0, dtype=torch.int32
    )
    seq = torch.tensor(seq_lens, dtype=torch.int32)
    fresh = [s == q and q > 1 for s, q in zip(seq_lens, query_lens)]
    common = CommonAttentionMetadata(
        query_start_loc=starts,
        query_start_loc_cpu=starts,
        seq_lens=seq,
        seq_lens_cpu_upper_bound=seq,
        max_seq_len=max(seq_lens),
        num_reqs=num_reqs,
        num_actual_tokens=int(starts[-1]),
        max_query_len=max(query_lens),
        block_table_tensor=torch.arange(num_reqs * 2000, dtype=torch.int32).view(
            num_reqs, 2000
        ),
        slot_mapping=torch.arange(int(starts[-1])),
        causal=True,
        is_prefilling=torch.tensor(fresh),
    )
    kwargs = {}
    if drafts is not None:
        kwargs = dict(
            num_accepted_tokens=torch.ones(num_reqs, dtype=torch.int32),
            num_decode_draft_tokens_cpu=torch.tensor(drafts, dtype=torch.int32),
        )
    num_spec = 0 if drafts is None else 3
    old, new = (
        make_builder(cls, num_spec).build(0, common, **kwargs)
        for cls in (gdn_attn.GDNAttentionMetadataBuilder, GDPMetadataBuilder)
    )
    assert (old.batch_ptr is not None) == (old.num_prefills > 0)
    unread = () if new.num_decodes else UNREAD
    for field in fields(old):
        a, b = getattr(old, field.name), getattr(new, field.name)
        if field.name in unread:
            assert b is None
        elif field.name == "nums_dict":
            assert repr(a) == repr(b)
        elif isinstance(a, torch.Tensor):
            assert a.dtype == b.dtype and torch.equal(a, b), field.name
        else:
            assert a == b, field.name

    if new.num_prefills:  # the fallback path adds the tables of the convolution
        if new.batch_ptr is None:
            add_conv1d_tables(new, CPU)
        assert torch.equal(new.batch_ptr, old.batch_ptr)
        assert torch.equal(new.token_chunk_offset_ptr, old.token_chunk_offset_ptr)
        assert repr(new.nums_dict) == repr(old.nums_dict)


def test_switch_selects_the_backend(monkeypatch):
    layer = object.__new__(gdp.MistralGDPAttention)
    monkeypatch.delenv("VLLM_ROCM_ML5_HOST_GDP_TABLES", raising=False)
    assert layer.get_attn_backend() is gdn_attn.GDNAttentionBackend
    monkeypatch.setenv("VLLM_ROCM_ML5_HOST_GDP_TABLES", "1")
    assert layer.get_attn_backend() is GDPAttentionBackend
    assert GDPAttentionBackend.get_builder_cls() is GDPMetadataBuilder
