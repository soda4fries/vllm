# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5 routed experts on gfx950 with FlyDSL kernels."""

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.experts.rocm_triton_mxfp4_moe import (
    RocmTritonMxfp4Mxfp8Experts,
)
from vllm.model_executor.utils import refill_derived
from vllm.models.mistral.mistral5.amd.mxfp4_decode_gfx950 import (
    fused_mxfp4_experts_decode,
)
from vllm.models.mistral.mistral5.amd.mxfp4_fragment_gfx950 import (
    fused_mxfp4_experts_fragment,
)
from vllm.models.mistral.mistral5.amd.mxfp4_prefill_gfx950 import (
    fused_mxfp4_experts_prefill,
    preshuffle_expert_weights,
)
from vllm.models.mistral.mistral5.amd.mxfp4_routed_experts import route_norm
from vllm.models.mistral.mistral5.amd.mxfp4_w2_skip_gfx950 import w2_to_rows

# Larger batches run the prefill kernels.
MAX_DECODE_TOKENS = 160
# Prefill batches up to this size gather the activations into MFMA fragment order.
MAX_FRAGMENT_TOKENS = 4096


class MistralFlydslMxfp4Experts(RocmTritonMxfp4Mxfp8Experts):
    """FlyDSL decode and prefill experts on preshuffled weights.

    Decode reads W2 from a second copy of its codes, in rows along the intermediate
    axis, so that it can skip the rows that meet zero activations.
    """

    @staticmethod
    def prepare_mxfp4_weights(
        layer, w13, w2, w13_scale, w2_scale, w13_bias, w2_bias, activation_key
    ) -> mk.Mxfp4MoEWeights:
        w13, w2, w13_scale, w2_scale, _, _ = (
            RocmTritonMxfp4Mxfp8Experts.prepare_mxfp4_weights(
                layer, w13, w2, w13_scale, w2_scale, w13_bias, w2_bias, activation_key
            )
        )
        # Refilled in place on reload: captured graphs keep its address.
        refill_derived(layer, "_experts_w2_rows", w2_to_rows(w2))
        w13, w13_scale, w2, w2_scale = preshuffle_expert_weights(
            w13, w13_scale, w2, w2_scale
        )
        return w13, w2, w13_scale, w2_scale, None, None

    def process_weights_after_loading(self, layer) -> None:
        self.w2_rows = layer._experts_w2_rows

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
        args = (output, hidden_states, w1, s1, w2, s2, topk_ids, topk_weights)
        tokens = hidden_states.shape[0]
        if tokens <= MAX_DECODE_TOKENS:
            norm = None
            if (pending := route_norm.get()) is not None:
                weight, eps, taken = pending
                norm, taken[0] = (weight, eps), True
            fused_mxfp4_experts_decode(*args, w2_rows=self.w2_rows, norm=norm)
        elif tokens <= MAX_FRAGMENT_TOKENS:
            fused_mxfp4_experts_fragment(*args)
        else:
            fused_mxfp4_experts_prefill(*args)
