# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5 routed experts on gfx950 with FlyDSL kernels."""

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.experts.rocm_triton_mxfp4_moe import (
    RocmTritonMxfp4Mxfp8Experts,
)
from vllm.models.mistral.mistral5.amd.mxfp4_decode_gfx950 import (
    fused_mxfp4_experts_decode,
)
from vllm.models.mistral.mistral5.amd.mxfp4_prefill_gfx950 import (
    fused_mxfp4_experts_prefill,
    preshuffle_expert_weights,
)

# Larger batches run the prefill kernels.
MAX_DECODE_TOKENS = 160


class MistralFlydslMxfp4Experts(RocmTritonMxfp4Mxfp8Experts):
    """FlyDSL decode and prefill experts on preshuffled weights."""

    @staticmethod
    def prepare_mxfp4_weights(
        layer, w13, w2, w13_scale, w2_scale, w13_bias, w2_bias, activation_key
    ) -> mk.Mxfp4MoEWeights:
        w13, w2, w13_scale, w2_scale, _, _ = (
            RocmTritonMxfp4Mxfp8Experts.prepare_mxfp4_weights(
                layer, w13, w2, w13_scale, w2_scale, w13_bias, w2_bias, activation_key
            )
        )
        w13, w13_scale, w2, w2_scale = preshuffle_expert_weights(
            w13, w13_scale, w2, w2_scale
        )
        return w13, w2, w13_scale, w2_scale, None, None

    def workspace_shapes(
        self,
        M,
        N,
        K,
        topk,
        global_num_experts,
        local_num_experts,
        expert_tokens_meta,
        activation,
    ):
        return (0,), (0,), (M, K)

    def apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ):
        assert expert_map is None and not apply_router_weight_on_input
        s1, s2 = self.w1_scale, self.w2_scale
        assert s1 is not None and s2 is not None
        run = (
            fused_mxfp4_experts_decode
            if hidden_states.shape[0] <= MAX_DECODE_TOKENS
            else fused_mxfp4_experts_prefill
        )
        run(output, hidden_states, w1, s1, w2, s2, topk_ids, topk_weights)
