# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5 implementation for AMD gfx950."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.linear import LinearBase


def verify_device(vllm_config: "VllmConfig") -> None:
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        raise NotImplementedError("Mistral 5 on ROCm requires gfx950.")
    parallel = vllm_config.parallel_config
    if parallel.pipeline_parallel_size > 1:
        # Shared DSA indices live in a stage-local buffer.
        raise NotImplementedError(
            "Mistral 5 on ROCm does not support pipeline parallelism (PP)."
        )
    if parallel.decode_context_parallel_size > 1:
        raise NotImplementedError(
            "Mistral 5 on ROCm does not support decode context parallelism (DCP)."
        )

    kv_transfer = vllm_config.kv_transfer_config
    hisparse = vllm_config.attention_config.hisparse_config
    # Offloading and automatic HiSparse can create connectors after this hook.
    if (
        (kv_transfer is not None and kv_transfer.is_kv_transfer_instance)
        or vllm_config.cache_config.kv_offloading_size is not None
        or (hisparse is not None and hisparse.auto_total_host_mem_gib is not None)
    ):
        raise NotImplementedError("Mistral 5 on ROCm does not support KV connectors.")

    if vllm_config.model_config is None:
        return
    from vllm.models.mistral.common.layer_pattern import get_mistral5_layer_specs

    config = vllm_config.model_config.hf_text_config
    for spec in get_mistral5_layer_specs(config):
        if not spec.is_linear_attention and not spec.use_sparse:
            raise NotImplementedError(
                f"Mistral 5 on ROCm does not support dense/off attention "
                f"in layer {spec.layer_idx}; non-GDP layers require sparse DSA."
            )


def use_exact_bf16_gemms(vllm_config: "VllmConfig", *layers: "LinearBase") -> bool:
    """Run these BF16 linears through `flydsl_exact_bf16`.

    Only where its kernels reproduce `rocm_unquantized_gemm_impl` bit for bit:
    skinny GEMMs and AITER's tuned GEMM enabled on a 256-CU gfx950.
    """
    from vllm import envs
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.utils.platform_utils import num_compute_units

    if not (
        envs.VLLM_ROCM_USE_SKINNY_GEMM
        and rocm_aiter_ops.is_tgemm_enabled()
        and not envs.VLLM_BATCH_INVARIANT
        and num_compute_units() == 256
        and vllm_config.lora_config is None
    ):
        return False
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.models.mistral.mistral5.amd.flydsl_exact_bf16 import (
        ExactBF16LinearMethod,
    )

    for layer in layers:
        assert type(layer.quant_method) is UnquantizedLinearMethod
        layer.quant_method = ExactBF16LinearMethod()
    return True


def mtp_serving_mode(vllm_config: "VllmConfig") -> str | None:
    """The measured MTP serving configuration, "tp1" or "tp2", else None.

    "tp2" is two tensor-parallel ranks with three MTP tokens and a BF16 cache.
    """
    spec = vllm_config.speculative_config
    if spec is None or spec.method != "mtp":
        return None
    parallel = vllm_config.parallel_config
    if parallel.world_size_across_dp == 1:
        return "tp1"
    if (
        parallel.world_size_across_dp == parallel.tensor_parallel_size == 2
        and vllm_config.num_scheduled_spec_tokens == 3
        and vllm_config.cache_config.cache_dtype == "bfloat16"
    ):
        return "tp2"
    return None
