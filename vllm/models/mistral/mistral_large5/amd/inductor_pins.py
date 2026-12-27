# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pin Inductor's runtime-benchmarked reduction configs on the gfx950 ML5 path.

Inductor benchmarks several launch configs for some generated reductions at
their first launch and keeps the fastest. VLLM_TRITON_FORCE_FIRST_CONFIG does
not reach these kernels: they use Inductor's own CachingAutotuner, not
triton.autotune. For the indexer key LayerNorm the candidates differ only in
XBLOCK, but XBLOCK changes the reduction tree, so each server start can round
the normalized index keys differently. Index scores then differ in the last
bits and, past 2048 context tokens, an occasional top-2048 selection flips.

Each pin below names a fused kernel and the config Released servers pick on
MI355X TP1. Pinned kernels skip benchmarking and always launch that config, so
outputs stay bit-identical to Released starts that made the same choice.
Kernels that do not match, and pins whose config is not a candidate, are left
to Inductor unchanged.
"""

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)

# (kernel-name fragment, config kwargs, num_warps)
PINS: tuple[tuple[str, dict[str, int], int], ...] = (
    # Indexer key LayerNorm + k-cache-write prologue. Released picks vary per
    # start among XBLOCK 1/4/16/...; 4 is the most frequent choice.
    ("indexer_k_cache_write_native_layer_norm", {"XBLOCK": 4}, 1),
    # Indexer query LayerNorm + MXFP8 quantize (same choice in every start
    # observed; pinned so a noisy benchmark cannot move it).
    ("mxfp8_quantize_native_layer_norm", {"XBLOCK": 1, "R0_BLOCK": 4096}, 8),
    # GDP gated RMSNorm prologue (same choice in every start observed).
    ("add_mean_mul_pow_rocm_unquantized_gemm_rsqrt_silu", {"XBLOCK": 8}, 1),
)

_installed = False


def _pin(name: str, configs: list) -> list:
    for fragment, kwargs, warps in PINS:
        if fragment not in name:
            continue
        keep = [c for c in configs if c.kwargs == kwargs and c.num_warps == warps]
        if keep:
            logger.info_once("Pinned Inductor config %s for %s", str(kwargs), fragment)
            return keep[:1]
        logger.warning_once("No candidate %s for %s; not pinned", str(kwargs), name)
    return configs


def install() -> None:
    """Filter candidate configs before Inductor benchmarks them."""
    global _installed
    if _installed:
        return
    from torch._inductor.runtime import triton_heuristics

    original = triton_heuristics.cached_autotune
    original_filter = triton_heuristics.filter_reduction_configs_for_determinism

    def select(inductor_meta, configs):
        # Apply the existing three pins while the full set is still available.
        # Let Torch make every other deterministic reduction choice.
        if inductor_meta.get("deterministic") and len(configs) > 1:
            configs = _pin(inductor_meta.get("kernel_name", ""), configs)
        return original_filter(inductor_meta, configs)

    triton_heuristics.filter_reduction_configs_for_determinism = select

    def cached_autotune(size_hints, configs, *args, **kwargs):
        meta = kwargs.get("inductor_meta") or {}
        name = meta.get("kernel_name", "")
        if name and len(configs) > 1:
            configs = _pin(name, configs)
        # Torch still permits timing pointwise candidates in deterministic
        # mode. Use the first legal choice if more than one remains.
        if meta.get("deterministic") and len(configs) > 1:
            logger.info_once("Deterministic first config for %s", name)
            configs = configs[:1]
        if envs.VLLM_ROCM_ML5_ZERO_RESIDUAL:
            from .gfx950_zero_residual import FillKernel

            if FillKernel.matches(meta):
                kwargs["caching_autotuner_cls"] = FillKernel
        return original(size_hints, configs, *args, **kwargs)

    triton_heuristics.cached_autotune = cached_autotune
    _installed = True
