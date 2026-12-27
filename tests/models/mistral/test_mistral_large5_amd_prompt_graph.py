# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which steps take which prefill graph with VLLM_ROCM_ML5_PREFILL_GRAPH_1K and _4K."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.models.mistral.mistral_large5.amd import gfx950_prompt_graph, rdna_decode
from vllm.v1.worker.gpu import cudagraph_utils as cg


def config(tp=1, quantization="mistral_large5", budget=16384):
    return NS(
        scheduler_config=NS(max_num_seqs=128, max_num_batched_tokens=budget),
        parallel_config=NS(
            tensor_parallel_size=tp,
            world_size_across_dp=tp,
            prefill_context_parallel_size=1,
        ),
        model_config=NS(max_model_len=131072, quantization=quantization),
        compilation_config=NS(
            use_breakable_cudagraph=False,
            prefill_cudagraph_capture_token_sizes=[1, 4, 512],
            decode_cudagraph_capture_request_sizes=[1],
            max_cudagraph_capture_size=512,
            max_decode_cudagraph_capture_tokens=None,
        ),
    )


def served(monkeypatch, switch, gfx950=True, joint="0", **kw):
    monkeypatch.setenv("VLLM_ROCM_ML5_PREFILL_GRAPH_1K", switch)
    monkeypatch.setenv("VLLM_ROCM_ML5_PREFILL_GRAPH_4K", joint)
    monkeypatch.setattr(rdna_decode, "GFX950", gfx950)
    monkeypatch.setattr(
        cg, "get_pp_group", lambda: NS(is_first_rank=True, is_last_rank=True)
    )
    monkeypatch.setattr(
        cg.current_platform, "get_global_graph_pool", lambda: None, raising=False
    )
    manager = cg.CudaGraphManager(
        config(**kw), torch.device("cpu"), CUDAGraphMode.FULL_AND_PIECEWISE, {4: 1}
    )
    manager._graphs_captured = True
    rows = {}
    for n in LENGTHS:
        desc = manager.dispatch(1, n, None, 0)
        rows[n] = desc.num_tokens if desc.cg_mode == CUDAGraphMode.PIECEWISE else None
    return rows


LENGTHS = (5, 43, 512, 513, 1008, 1009, 1024, 1025, 2047, 2048, 3072, 4095, 4096, 8192)
RELEASE = dict.fromkeys(LENGTHS) | {5: 512, 43: 512, 512: 512}


def test_only_exact_prompts_take_the_graph(monkeypatch):
    assert served(monkeypatch, "0") == RELEASE
    assert served(monkeypatch, "1") == RELEASE | {1009: 1024, 1024: 1024}


def test_joint_graphs_take_exact_fits_only(monkeypatch):
    joint = {2048: 2048, 3072: 3072, 4096: 4096}
    assert served(monkeypatch, "0", joint="1") == RELEASE | joint
    both = served(monkeypatch, "1", joint="1")
    assert both == RELEASE | joint | {1009: 1024, 1024: 1024}
    assert [n for n in LENGTHS if gfx950_prompt_graph.fits(n)] == [1009, 1024, *joint]


@pytest.mark.parametrize(
    "kw", [{"gfx950": False}, {"tp": 2}, {"quantization": None}, {"budget": 512}]
)
def test_other_setups_keep_the_release_graphs(monkeypatch, kw):
    assert served(monkeypatch, "1", joint="1", **kw) == RELEASE
