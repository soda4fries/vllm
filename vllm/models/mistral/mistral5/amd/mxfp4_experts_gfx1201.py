# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NemoChonk-Nano's packed MXFP4 experts at TP2 on gfx1201.

All batches run FlyDSL kernels on BF16 activations. W2 is kept in a K-major
layout: batches of up to `MAX_DECODE_TOKENS` tokens skip its rows for zero
activations, larger batches run WMMA on the same bytes. Within each of the
two paths a token's output does not depend on the other tokens of the batch.
"""

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.experts.rocm_triton_mxfp4_moe import (
    RocmTritonMxfp4Mxfp8Experts,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.models.mistral.mistral5.amd.flydsl_moe_gfx1151 import (
    flydsl_compact_sort,
    flydsl_sum_top10,
)
from vllm.models.mistral.mistral5.amd.flydsl_moe_gfx1201 import (
    MAX_BUF_BYTES,
)
from vllm.models.mistral.mistral5.amd.mxfp4_w1_gfx1201 import (
    TOPK,
    w1_decode,
    w1_prefill,
)
from vllm.models.mistral.mistral5.amd.mxfp4_w2_gfx1201 import (
    HIDDEN,
    INTERMEDIATE,
    repack_w2_k_major,
    w2_decode,
    w2_prefill,
)
from vllm.platforms import current_platform

NUM_EXPERTS = 512
MAX_DECODE_TOKENS = 48
# Prefill blocks of 64 routes of one expert.
PREFILL_BLOCK = 64


class Gfx1201Mxfp4Experts(RocmTritonMxfp4Mxfp8Experts):
    """NemoChonk-Nano at TP2: 512 experts, hidden 768, intermediate 2048 per
    rank, top-10."""

    @staticmethod
    def _supports_current_device() -> bool:
        if not current_platform.is_rocm():
            return False
        from vllm.platforms.rocm import on_gfx1201

        return on_gfx1201()

    @staticmethod
    def _supports_batch_invariance() -> bool:
        return False

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        supported, reason = RocmTritonMxfp4Mxfp8Experts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )
        if not supported:
            return supported, reason
        shape = (
            moe_config.num_experts,
            moe_config.hidden_dim,
            moe_config.intermediate_size_per_partition,
            moe_config.experts_per_token,
        )
        if shape != (NUM_EXPERTS, HIDDEN, INTERMEDIATE, TOPK):
            return False, f"kernels are built for one shape, got {shape}"
        if moe_config.moe_parallel_config.tp_size != 2:
            return False, "kernels are built for TP2"
        return True, None

    @staticmethod
    def prepare_mxfp4_weights(
        layer: torch.nn.Module,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
        activation_key: QuantKey | None,
    ) -> mk.Mxfp4MoEWeights:
        w13, w2, w13_scale, w2_scale, _, _ = (
            RocmTritonMxfp4Mxfp8Experts.prepare_mxfp4_weights(
                layer,
                w13,
                w2,
                w13_scale,
                w2_scale,
                w13_bias,
                w2_bias,
                activation_key,
            )
        )
        # Both W2 kernels read the K-major layout, kept under the loaded shape.
        w2, w2_scale = repack_w2_k_major(w2, w2_scale)
        return w13, w2, w13_scale, w2_scale, None, None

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
        assert topk_ids.dtype == torch.int32 and topk_weights.dtype == torch.float32
        tokens = hidden_states.shape[0]
        if not tokens:
            return
        clamp = self.activation_config.activation_clamped_relu2_limit
        s1, s2 = self.w1_scale, self.w2_scale
        assert clamp is not None and s1 is not None and s2 is not None
        routes = topk_ids.numel()
        x = hidden_states.contiguous()
        topk_ids = topk_ids.contiguous()
        topk_weights = topk_weights.contiguous()
        act = workspace13.view(routes, INTERMEDIATE)
        down = workspace2.view(torch.float32).view(routes, HIDDEN)
        if tokens <= MAX_DECODE_TOKENS:
            max_mt = 1 if tokens <= 16 else 3
            tiles = flydsl_compact_sort(topk_ids, 16 * max_mt)
            w1_decode(x, w1, s1, act, tiles, max_mt, clamp)
            w2_decode(act, w2, s2, down, topk_ids, tiles[2], topk_weights)
        else:
            # The kernels address their buffers with 32-bit byte offsets.
            assert max(act.nbytes, down.nbytes, x.nbytes) <= MAX_BUF_BYTES
            sorted_ids, expert_ids, num_padded = moe_align_block_size(
                topk_ids.clamp_min(0), PREFILL_BLOCK, NUM_EXPERTS, pad_sorted_ids=True
            )
            w1_prefill(x, w1, s1, act, sorted_ids, expert_ids, num_padded, clamp)
            w2_prefill(
                act,
                w2,
                s2,
                down,
                topk_ids,
                topk_weights,
                sorted_ids,
                expert_ids,
                num_padded,
            )
        flydsl_sum_top10(down, tokens, output)
