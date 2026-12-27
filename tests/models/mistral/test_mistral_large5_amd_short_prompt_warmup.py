# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Start-up compiles the index kernels that only short prompts reach."""

from types import SimpleNamespace as NS

import pytest
import torch
from triton.backends.amd.compiler import HIPBackend
from triton.runtime.jit import create_function_from_signature

from vllm.models.mistral.mistral_large5.amd import indexer as indexer_module
from vllm.v1.attention.backends.mla import indexer as backend
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.attention.ops import rocm_aiter_mla_sparse
from vllm.v1.worker import workspace
from vllm.v1.worker.gpu import warmup


class Indexer:
    is_fp8 = True
    n_heads_padded, head_dim, max_model_len = 16, 128, 4096
    k_cache = NS(kv_cache=torch.zeros((2, 64, 132), dtype=torch.uint8))


class Cache:
    pass


class ChunkMetadata:
    def __init__(self):
        self.compiled = []

    def get_warmup_keys(self, vllm_config):
        return [NS(query_slice_stop=stop) for stop in (1, 15, 16)]

    def compile_many(self, keys):
        self.compiled += [key.query_slice_stop for key in keys]


@pytest.mark.parametrize("max_rows", [4, 32, 256, 2048])
def test_every_row_count_has_a_warm_split(monkeypatch, max_rows):
    builder = NS(
        expanded_block_table_buffer=torch.zeros((max_rows, 64), dtype=torch.int32),
        decode_seq_lens_buffer=torch.ones(max_rows, dtype=torch.int32),
    )
    group = NS(layer_names=["index"], get_metadata_builder=lambda i: builder)
    runner = NS(
        get_model=lambda: NS(modules=lambda: [object(), Indexer()]),
        compilation_config=NS(static_forward_context={"index": Cache()}),
        attn_groups=[[group]],
        vllm_config=None,
    )
    chunks = ChunkMetadata()
    splits = set()

    def score(q, cache, weights, lengths, tables, max_model_len):
        rows = q.shape[0]
        assert q.shape == (rows, 1, 16, 128) and cache.shape == (2, 64, 1, 132)
        assert weights.shape == (rows, 16) and tables.shape == (rows, 64)
        assert lengths.shape == (rows,) and not lengths.any()
        splits.add(1024 // rows)

    monkeypatch.setattr(indexer_module, "MistralLarge5Indexer", Indexer)
    monkeypatch.setattr(indexer_module, "MistralIndexerCache", Cache)
    monkeypatch.setattr(backend, "_BUILD_PREFILL_CHUNK_METADATA_KERNEL", chunks)
    monkeypatch.setattr(
        rocm_aiter_mla_sparse, "rocm_fp8_paged_mqa_logits_triton", score
    )
    warmup._warmup_short_prompt_index(runner)
    assert splits == {1024 // rows for rows in range(1, min(max_rows, 1024) + 1)}
    assert chunks.compiled == [1]


def test_models_without_the_index_are_left_alone():
    runner = NS(
        get_model=lambda: NS(modules=lambda: [object()]),
        compilation_config=NS(static_forward_context={}),
        attn_groups=[],
    )
    warmup._warmup_short_prompt_index(runner)


@pytest.fixture
def scorer_keys(monkeypatch: pytest.MonkeyPatch):
    """Triton's gfx950 compile key of every launch of the paged scorer."""
    kernel = rocm_aiter_mla_sparse._fp8_paged_mqa_logits_decode_kernel
    bind = create_function_from_signature(kernel.signature, kernel.params, HIPBackend)
    keys = set()

    class Launcher:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                params, specialization, options = bind(*args, **kwargs)
                assert grid[1] == params["N_SPLITS"]
                keys.add(
                    (
                        params["NEXT_N"],
                        params["N_SPLITS"],
                        str(specialization),
                        str(options),
                    )
                )

            return launch

    monkeypatch.setattr(
        rocm_aiter_mla_sparse, "_fp8_paged_mqa_logits_decode_kernel", Launcher()
    )
    monkeypatch.setattr(rocm_aiter_mla_sparse, "_decode_cu_count", lambda: 256)
    return keys


@pytest.mark.parametrize("rank", [0, 1])
def test_tp2_start_up_compiles_every_scorer_that_mtp3_reaches(
    monkeypatch: pytest.MonkeyPatch, scorer_keys: set, rank: int
):
    # profiles/tp2-8k.yaml with the server's default of 1,024 requests.
    max_reqs, max_tokens, max_len, window = 1024, 16384, 135168, 4
    config = NS(
        kernel_config=NS(enable_jit_warmup=True),
        speculative_config=NS(method="mtp", enable_adaptive_verification=False),
        num_scheduled_spec_tokens=window - 1,
        num_speculative_tokens=window - 1,
        parallel_config=NS(world_size_across_dp=2, tensor_parallel_size=2, rank=rank),
        cache_config=NS(cache_dtype="bfloat16"),
    )
    assert backend._use_flattening(config)

    builder = object.__new__(backend.DeepseekV32IndexerMetadataBuilder)
    builder.vllm_config, builder.supports_varlen = config, False
    builder.decode_seq_lens_buffer = torch.ones(max_tokens, dtype=torch.int32)
    builder.decode_lens_buffer = torch.ones(max_tokens, dtype=torch.int32)
    builder.arange_buffer = torch.arange(max_tokens, dtype=torch.int32)
    builder.expanded_block_table_buffer = torch.zeros(
        (min(max_reqs * window, max_tokens), 16), dtype=torch.int32
    )
    monkeypatch.setattr(backend, "_PREPARE_UNIFORM_DECODE_KERNEL", lambda *_: None)

    # Large caches and workspaces live on the meta device: Triton specializes on
    # storage size and pointer alignment only.
    indexer = Indexer()
    indexer.max_model_len = max_len
    indexer.k_cache = NS(
        kv_cache=torch.empty((2**20, 64, 132), dtype=torch.uint8, device="meta")
    )
    manager = workspace.WorkspaceManager(torch.device("meta"))
    monkeypatch.setattr(workspace, "_manager", manager)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    # The memory profile reserves the most decode rows before warm-up.
    rocm_aiter_mla_sparse._decode_logits_workspace(max_reqs * window, max_len)

    def serve(query_lens: list[int]) -> int:
        lens = torch.tensor(query_lens, dtype=torch.int32)
        starts = torch.cat([lens.new_zeros(1), lens.cumsum(0)]).int()
        step = NS(
            max_query_len=max(query_lens),
            num_reqs=len(query_lens),
            num_actual_tokens=sum(query_lens),
            query_start_loc_cpu=starts,
        )
        n, _, rows, _ = split_decodes_and_prefills(step, decode_threshold=window)
        seq_lens, table, decode_lens, _, padded = builder._prepare_decode_tensors(
            seq_lens=lens[:n] + 100,
            block_table=torch.zeros((n, 16), dtype=torch.int32),
            decode_lens=lens[:n],
            decode_lens_cpu=lens[:n],
            query_start_loc=starts[:n],
            num_decodes=n,
            num_decode_tokens=rows,
            use_native=False,
            next_n=window,
            max_decode_len=int(lens[:n].max()),
        )
        assert not padded
        q = torch.empty((sum(query_lens), 16, 128), dtype=torch.float8_e4m3fn)
        rocm_aiter_mla_sparse.rocm_fp8_paged_mqa_logits_triton(
            q[:rows].reshape(decode_lens.shape[0], -1, 16, 128),
            indexer.k_cache.kv_cache.unsqueeze(-2),
            torch.empty((sum(query_lens), 16))[:rows],
            seq_lens.unsqueeze(-1),
            table,
            max_len,
        )
        return rows

    # Running requests verify whole windows. A prompt of up to one window counts as
    # a decode, and a longer prompt keeps the step out of the decode graphs.
    capacity = builder.expanded_block_table_buffer.shape[0]
    reached = {
        serve([window] * (rows // window) + [rows % window] * (rows % window > 0) + [9])
        for rows in range(1, capacity + 1)
    }
    assert reached == set(range(1, capacity + 1))
    served = set(scorer_keys)
    assert {next_n for next_n, *_ in served} == {1}
    assert {splits for _, splits, *_ in served} == {
        min(256, max(1, 1024 // rows)) for rows in reached
    }

    group = NS(layer_names=["index"], get_metadata_builder=lambda i: builder)
    runner = NS(
        get_model=lambda: NS(modules=lambda: [indexer]),
        compilation_config=NS(static_forward_context={"index": Cache()}),
        attn_groups=[[group]],
        model_config=NS(quantization="mistral_large5"),
        vllm_config=config,
        decode_query_len=window,
    )
    chunks = ChunkMetadata()
    monkeypatch.setattr(indexer_module, "MistralLarge5Indexer", Indexer)
    monkeypatch.setattr(indexer_module, "MistralIndexerCache", Cache)
    monkeypatch.setattr(backend, "_BUILD_PREFILL_CHUNK_METADATA_KERNEL", chunks)
    monkeypatch.setattr(warmup, "_warmup_bf16_sparse_mqa", lambda runner: None)
    monkeypatch.setattr(warmup, "run_mixed_prefill_decode_warmup", lambda *_, **__: 1)
    platform = warmup.current_platform
    monkeypatch.setattr(platform, "is_rocm", lambda: True)
    monkeypatch.setattr(platform, "is_device_capability", lambda *_: True)

    scorer_keys.clear()
    warmup._warmup_mistral_mtp(runner, None, None)
    assert not scorer_keys and not chunks.compiled

    monkeypatch.setenv("VLLM_ROCM_ML5_SHORT_PROMPT_FIX", "1")
    warmup._warmup_mistral_mtp(runner, None, None)
    assert scorer_keys == served
    assert chunks.compiled == [1]
