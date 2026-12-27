# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prompt graphs above 512 rows for gfx950 TP1 that keep the released bits.

A prompt above the largest prefill graph runs about 1,900 launches one by one,
and the host is slower than the GPU. Padding it to a graph is not free of
effects: hipBLASLt and AITER pick BF16 kernels by row count, and those kernels
add in different orders. Each entry of `SIZES` maps a graph to the shortest
prompt that gets the same kernels, so shorter prompts keep running unpadded.
"""

from typing import TYPE_CHECKING

from vllm import envs

if TYPE_CHECKING:
    from vllm.config import VllmConfig

SIZES = {1024: 1009}
# Several prompts in one step. Above 1,024 rows only an exact fit is proven.
JOINT_SIZES = {2048: 2048, 3072: 3072, 4096: 4096}


def fits(rows: int) -> bool:
    """Whether a prompt-only step of `rows` tokens takes one of these graphs."""
    return any(low <= rows <= n for n, low in _enabled().items())


def _enabled() -> dict[int, int]:
    graphs = SIZES if envs.VLLM_ROCM_ML5_PREFILL_GRAPH_1K else {}
    return graphs | JOINT_SIZES if envs.VLLM_ROCM_ML5_PREFILL_GRAPH_4K else graphs


def sizes(config: "VllmConfig") -> dict[int, int]:
    """Extra prefill graph sizes, each with the shortest prompt it may serve."""
    graphs = _enabled()
    if not graphs:
        return {}
    from vllm.models.mistral.mistral_large5.amd.rdna_decode import GFX950

    captured = config.compilation_config.prefill_cudagraph_capture_token_sizes or [0]
    parallel = config.parallel_config
    if (
        not GFX950
        or config.model_config.quantization != "mistral_large5"
        or parallel.tensor_parallel_size != 1
        or parallel.world_size_across_dp != 1
        or parallel.prefill_context_parallel_size != 1
    ):
        return {}
    budget = config.scheduler_config.max_num_batched_tokens
    return {n: low for n, low in graphs.items() if max(captured) < low and n <= budget}
