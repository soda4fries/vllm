# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Overlap local ML5 expert work with TP2 communication on gfx950."""

import torch

from vllm import envs
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.models.mistral.mistral_large5.amd.wide_residual import (
    FUSED_WIDE,
    quantized_input,
)
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)


def eligible(vllm_config, config, wide: bool) -> bool:
    enabled = (
        envs.VLLM_ROCM_ML5_TP2_SHARED_OVERLAP
        if wide
        else envs.VLLM_ROCM_ML5_TP2_DRAFT_OVERLAP
    )
    if not enabled or not FUSED_WIDE:
        return False
    p = vllm_config.parallel_config
    spec = vllm_config.speculative_config
    return (
        p.tensor_parallel_size == p.world_size_across_dp == 2
        and p.prefill_context_parallel_size == 1
        and not p.disable_custom_all_reduce
        and envs.VLLM_ROCM_USE_AITER_CUSTOM_AR
        # Only the deterministic 8K profile has passed paired parity.
        and envs.VLLM_ROCM_ML5_PREFILL_OVERLAP
        and envs.VLLM_ROCM_GFX950_LARGE_AR
        and envs.VLLM_TRITON_FORCE_FIRST_CONFIG
        and not envs.VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE
        and vllm_config.compilation_config.inductor_compile_config.get(
            "deterministic", False
        )
        and vllm_config.model_config.dtype == torch.bfloat16
        and vllm_config.cache_config.cache_dtype == "bfloat16"
        and not p.enable_expert_parallel
        and not p.use_ubatching
        and spec is not None
        and spec.method == "mtp"
        and spec.num_speculative_tokens == 3
        and not envs.VLLM_MISTRAL_MTP_SUFFIX_ASSIST
        and (
            not envs.VLLM_MISTRAL_MTP_SUFFIX_CONSENSUS or envs.VLLM_ROCM_ML5_TP2_ASSIST
        )
        and (config.hidden_size, config.moe_latent_size) == (3072, 768)
        and (config.n_routed_experts, config.num_experts_per_tok) == (512, 10)
        and config.moe_intermediate_size == 4096
        and config.n_shared_experts == 1
    )


def _begin(
    local: torch.Tensor,
    data: torch.Tensor,
    scale: torch.Tensor | None,
    name: LayerNameType,
) -> torch.Tensor:
    from .moe import _prefill_shared_reduce, _use_side_stream

    moe = get_forward_context().no_compile_layers[_resolve_layer_name(name)]
    x = data if scale is None else quantized_input(data, scale)
    if not _use_side_stream(local.shape[0], 4):
        shared = moe.shared_experts(x)
        if moe.prefill_overlap:
            return _prefill_shared_reduce(shared, name)
        return tensor_model_parallel_all_reduce(shared)

    # The local argument orders this launch after the routed fork. Its done
    # event precedes these GEMMs on the same stream, so the route can join early.
    moe.shared_start.record()
    with torch.cuda.stream(moe.side):
        moe.shared_start.wait()
        shared = moe.shared_experts(x)
        moe.shared_done.record()
    data.record_stream(moe.side)
    if scale is not None:
        scale.record_stream(moe.side)
    return shared


def _finish(
    shared: torch.Tensor,
    routed: torch.Tensor,
    data: torch.Tensor,
    scale: torch.Tensor | None,
    name: LayerNameType,
) -> torch.Tensor:
    from .moe import _use_side_stream

    # routed orders both collectives on the main stream. Keep data and scale
    # live until the wait, including when Inductor recycles activation storage.
    if _use_side_stream(routed.shape[0], 4):
        moe = get_forward_context().no_compile_layers[_resolve_layer_name(name)]
        moe.shared_done.wait()
        shared.record_stream(torch.cuda.current_stream())
        return tensor_model_parallel_all_reduce(shared)
    # The serial and PF11 branches already reduced. Return fresh storage to
    # satisfy the functional op schema without a pre-wait clone on decode.
    return shared.clone()


direct_register_custom_op(
    op_name="ml5_tp2_shared_begin",
    op_func=_begin,
    fake_impl=lambda local, data, scale, name: local.new_empty((local.shape[0], 3072)),
)
direct_register_custom_op(
    op_name="ml5_tp2_shared_finish",
    op_func=_finish,
    fake_impl=lambda shared, routed, data, scale, name: torch.empty_like(shared),
)


def overlap_shared(moe, ffn_input, shortcut, local):
    if isinstance(ffn_input, QuantizedActivation):
        data, scale = ffn_input.data, ffn_input.scale
    else:
        data, scale = ffn_input, None
    name = _encode_layer_name(moe.name)
    shared = torch.ops.vllm.ml5_tp2_shared_begin(local, data, scale, name)
    torch.ops.vllm.ml5_join_inplace(local, shared, shortcut, name)
    # Keep the routed reduction and RMSNorm visible to AITER fusion.
    routed = tensor_model_parallel_all_reduce(local)
    routed, _ = moe.routed_expert_up_proj(moe.routed_expert_norm(routed))
    shared = torch.ops.vllm.ml5_tp2_shared_finish(shared, routed, data, scale, name)
    return routed, shared
