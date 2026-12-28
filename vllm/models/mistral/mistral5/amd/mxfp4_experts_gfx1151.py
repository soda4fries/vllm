# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NemoChonk-Nano's packed MXFP4 experts on gfx1151, on BF16 activations.

Batches of up to `MAX_DECODE_TOKENS` tokens run W1 with the clamped ReLU², then
W2 from a K-major copy that skips zero activations, both reading packed scales
when the checkpoint's scales pack. Larger batches run the
FlyDSL prefill GEMMs on the row-major weights, over expert-sorted routes from
`SORTED_MIN_TOKENS` tokens. Batches whose buffers pass the 32-bit buffer offset
limit run the parent's MXFP8 Triton experts.
"""

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.experts.rocm_triton_mxfp4_moe import (
    RocmTritonMxfp4Mxfp8Experts,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.model_executor.utils import refill_derived
from vllm.models.mistral.mistral5.amd.flydsl_moe_gfx1151 import (
    flydsl_compact_sort,
    flydsl_sum_top10,
)
from vllm.models.mistral.mistral5.amd.mxfp4_packed_scales_gfx1151 import (
    pack_scales,
    packed_experts,
    w1_escapes,
    w2_packed_gemv,
)
from vllm.models.mistral.mistral5.amd.mxfp4_prefill_gfx1151 import grouped_prefill
from vllm.models.mistral.mistral5.amd.mxfp4_prefill_sorted_gfx1151 import (
    sorted_prefill,
)
from vllm.models.mistral.mistral5.amd.mxfp4_w1_gfx1151 import (
    TOPK,
    w1_gemv,
    w1_wmma,
)
from vllm.models.mistral.mistral5.amd.mxfp4_w1_gfx1151 import K as HIDDEN
from vllm.models.mistral.mistral5.amd.mxfp4_w1_gfx1151 import N as INTERMEDIATE
from vllm.models.mistral.mistral5.amd.mxfp4_w2_zskip_gfx1151 import (
    ROUTE_DIRECT,
    ROUTE_GROUPS,
    ROUTE_SORTED,
    build_w2_zskip,
    repack_w2_k_major,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

NUM_EXPERTS = 512
MAX_DECODE_TOKENS = 48
# Up to this many tokens, W1 runs one GEMV per route (grouped by expert).
MAX_GEMV_TOKENS = 4
# From this many tokens, prefill runs on compact expert-sorted routes.
SORTED_MIN_TOKENS = 2560
# The FlyDSL prefill kernels address their buffers with 32-bit byte offsets.
MAX_PREFILL_TOKENS = ((1 << 31) - 1) // (TOPK * INTERMEDIATE * 2)


@triton.jit
def _group_routes(Ids, Groups, routes, BLOCK: tl.constexpr):
    # Stable rank sort of the routes by expert. Only the first route of each
    # expert carries its route count; every entry keeps its original route.
    slot = tl.program_id(0)
    expert = tl.load(Ids + slot)
    offsets = tl.arange(0, BLOCK)
    ids = tl.load(Ids + offsets, offsets < routes, 512)
    same = ids == expert
    earlier = same & (offsets < slot)
    rank = tl.sum(((ids < expert) | earlier).to(tl.int32), 0)
    count = tl.sum(same.to(tl.int32), 0)
    first = tl.min(tl.where(same, offsets, BLOCK), 0)
    tl.store(Groups + 2 * rank, (expert << 16) | tl.where(slot == first, count, 0))
    tl.store(Groups + 2 * rank + 1, slot)


def group_routes(topk_ids: torch.Tensor) -> torch.Tensor:
    routes = topk_ids.numel()
    groups = topk_ids.new_empty((routes, 2))
    _group_routes[(routes,)](
        topk_ids, groups, routes, triton.next_power_of_2(routes), num_warps=1
    )
    return groups


class Gfx1151Mxfp4Experts(RocmTritonMxfp4Mxfp8Experts):
    """NemoChonk-Nano at TP1: 512 experts, hidden 768, intermediate 4096, top-10."""

    @staticmethod
    def _supports_current_device() -> bool:
        if not current_platform.is_rocm():
            return False
        from vllm.platforms.rocm import on_gfx1151

        return on_gfx1151()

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
            return False, f"decode kernels are built for one shape, got {shape}"
        return True, None

    # Decode scales packed by `pack_scales`, if the checkpoint's scales pack.
    packed_scales: tuple[torch.Tensor, torch.Tensor] | None = None
    # No packed W1 row escaped, so the W1 GEMV can read the packed rows too.
    packs_w1 = False

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Prefill keeps the row-major W2; decode reads a K-major copy.
        w2, s2 = repack_w2_k_major(layer.w2_weight, layer.w2_weight_scale)
        self.w2_k_major = refill_derived(layer, "_experts_w2_k_major", w2)
        self.s2_k_major = refill_derived(layer, "_experts_s2_k_major", s2)
        packed = pack_scales(
            layer.w13_weight,
            layer.w13_weight_scale,
            layer.w2_weight,
            layer.w2_weight_scale,
        )
        if packed is None:
            if self.packed_scales is not None:
                raise ValueError("Reloaded expert scales no longer pack")
            logger.warning_once("gfx1151 expert scales do not pack, keeping E8M0")
            return
        p1, p2, kept = packed
        packs_w1 = not w1_escapes(p1)
        if self.packed_scales is None:
            self.packs_w1 = packs_w1
        elif self.packs_w1 and not packs_w1:
            raise ValueError("Reloaded W1 expert scales no longer pack")
        # Captured graphs read these tensors across a layerwise reload.
        self.packed_scales = (
            refill_derived(layer, "_experts_packed_s1", p1),
            refill_derived(layer, "_experts_packed_s2", p2),
        )
        logger.info_once("Using gfx1151 packed MXFP4 expert scales")
        logger.debug("Expert scale rows kept as E8M0: %d", kept)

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
        tokens = hidden_states.shape[0]
        if tokens > MAX_PREFILL_TOKENS:
            return super().apply(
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
            )
        assert expert_map is None and not apply_router_weight_on_input
        assert topk_ids.dtype == torch.int32 and topk_weights.dtype == torch.float32
        if not tokens:
            return
        clamp = self.activation_config.activation_clamped_relu2_limit
        assert clamp is not None and self.w1_scale is not None
        routes = topk_ids.numel()
        x = hidden_states.contiguous()
        topk_ids = topk_ids.contiguous()
        act = workspace13.view(routes, INTERMEDIATE)
        down = workspace2.view(torch.float32).view(routes, HIDDEN)
        if tokens > MAX_DECODE_TOKENS:
            prefill = grouped_prefill if tokens < SORTED_MIN_TOKENS else sorted_prefill
            prefill(
                x,
                w1,
                self.w1_scale,
                w2,
                self.w2_scale,
                topk_ids,
                topk_weights.contiguous(),
                clamp,
                act,
                down,
                output,
            )
            return
        packed = self.packed_scales
        if tokens > MAX_GEMV_TOKENS and packed is not None:
            packed_experts(
                x,
                w1,
                self.w1_scale,
                self.w2_k_major,
                self.s2_k_major,
                *packed,
                topk_ids,
                topk_weights.contiguous(),
                clamp,
                act,
                down,
                output,
            )
            return
        if tokens <= MAX_GEMV_TOKENS and packed is not None and self.packs_w1:
            groups = group_routes(topk_ids) if tokens > 1 else None
            w1_gemv(x, w1, packed[0], act, topk_ids, groups, clamp)
            w2_packed_gemv(
                act,
                self.w2_k_major,
                self.s2_k_major,
                packed[1],
                down,
                topk_ids,
                groups,
                topk_weights.contiguous(),
            )
            flydsl_sum_top10(down, tokens, output)
            return
        if tokens > MAX_GEMV_TOKENS:
            max_mt = 1 if tokens <= 16 else 3
            tiles = flydsl_compact_sort(topk_ids, 16 * max_mt)
            waves = 4 if tokens <= 16 else 8
            w1_wmma(x, w1, self.w1_scale, act, tiles, max_mt, waves, clamp)
            mode, waves, aux = ROUTE_SORTED, 8, tiles[2]
        else:
            groups = group_routes(topk_ids) if tokens > 1 else None
            w1_gemv(x, w1, self.w1_scale, act, topk_ids, groups, clamp)
            if groups is None:
                mode, waves, aux = ROUTE_DIRECT, 16, topk_ids
            else:
                mode, waves, aux = ROUTE_GROUPS, 8, groups
        build_w2_zskip(mode, waves)(
            act.view(-1).view(torch.int32),
            self.w2_k_major.view(-1).view(torch.int32),
            self.s2_k_major.view(-1),
            down.view(-1),
            topk_ids.view(-1),
            aux.view(-1),
            topk_weights.contiguous().view(-1),
            routes,
            torch.cuda.current_stream(),
        )
        flydsl_sum_top10(down, tokens, output)
