# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5's routed latent shortcut and shared MLP for ROCm."""

from collections.abc import Callable
from functools import partial
from typing import Literal

import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm import envs
from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    GateLinear,
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import RoutedScaleMode
from vllm.model_executor.layers.fused_moe.router.base_router import get_moe_padding_mask
from vllm.model_executor.layers.fused_moe.router.custom_routing_router import (
    CustomRoutingRouter,
)
from vllm.model_executor.layers.fused_moe.router.rocm_sigmoid_bias_flat_topk import (
    sigmoid_bias_flat_topk,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod
from vllm.models.mistral.mistral5.amd import moe_overlap_gfx1201 as overlap_ops
from vllm.models.mistral.mistral5.amd import tp2_comm_gfx1201 as tp2_comm
from vllm.models.mistral.mistral5.amd import warmup_gfx1201
from vllm.models.mistral.mistral5.amd.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral5.amd.wide_residual import WideResidualReadout
from vllm.platforms import current_platform
from vllm.utils.torch_utils import aux_stream

RouterBiasSpace = Literal["logit", "score"]


def sigmoid_bias_routing(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    *,
    router_biases: torch.Tensor | None,
    routed_scale: float,
    bias_space: RouterBiasSpace,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bias selects experts; unbiased sigmoid scores determine their weights."""
    del hidden_states
    if not renormalize:
        raise ValueError("ML5 sigmoid routing requires renormalization")
    if bias_space not in ("logit", "score"):
        raise ValueError(f"Unknown ML5 router bias space: {bias_space}")

    if is_padding is None:
        is_padding = get_moe_padding_mask(gating_output.shape[0])
    if (
        gating_output.is_cuda
        and gating_output.dtype == torch.float32
        and gating_output.stride(-1) == 1
        and router_biases is not None
        and router_biases.is_contiguous()
        and (is_padding is None or is_padding.is_contiguous())
    ):
        shape = (gating_output.shape[0], topk)
        weights = torch.empty(shape, device=gating_output.device, dtype=torch.float32)
        ids = torch.empty(shape, device=gating_output.device, dtype=torch.int32)
        sigmoid_bias_flat_topk(
            gating_output,
            router_biases,
            weights,
            ids,
            need_renorm=True,
            routed_scaling_factor=routed_scale,
            bias_on_logits=bias_space == "logit",
            is_padding=is_padding,
        )
        return weights, ids

    logits = gating_output.float()
    scores = logits.sigmoid()
    if router_biases is None:
        keys = scores
    elif bias_space == "logit":
        keys = logits + router_biases.float()
        keys = torch.where(keys.isnan(), -torch.inf, keys)
        scores = torch.where(scores.isnan(), 0.0, scores)
    else:
        keys = scores + router_biases.float()
    # Match the checkpoint router's lower-expert-ID tie break.
    ids = torch.argsort(keys, dim=-1, descending=True, stable=True)[:, :topk]
    weights = scores.gather(-1, ids)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    weights = weights * routed_scale
    ids = ids.to(torch.int32)
    if is_padding is not None:
        weights = weights.masked_fill(is_padding[:, None], 0.0)
        ids = ids.masked_fill(is_padding[:, None], -1)
    return weights.contiguous(), ids.contiguous()


def _tp2_route(
    hidden_states: torch.Tensor,
    gate_input: torch.Tensor,
    topk: int,
    renormalize: bool,
    *,
    gate: GateLinear,
    route: Callable,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gate and route half of the batch on each of two TP ranks.

    `gate_input` arrives in the router-logits slot of the MoE op, where the
    row count is concrete. Each rank gates and routes its half of the rows,
    and an all-gather of the bitcast weights and ids gives both ranks the
    full routing. Smaller batches, and batches past the gate's single-kernel
    range, run the gate on every rank.
    """
    rows = gate_input.shape[0]
    if not (512 <= rows <= 4096 and gate_input.dtype == torch.bfloat16):
        logits, _ = gate(gate_input)
        return route(hidden_states, logits, topk, renormalize)

    count = (rows + 1) // 2
    start = get_tensor_model_parallel_rank() * count
    shard = slice(start, start + count)
    mask = get_moe_padding_mask(rows)
    logits, _ = gate(gate_input[shard])
    weights, ids = route(
        hidden_states[shard],
        logits,
        topk,
        renormalize,
        is_padding=None if mask is None else mask[shard],
    )
    packed = torch.cat((weights.view(torch.int32), ids), dim=1)
    if packed.shape[0] < count:
        packed = torch.nn.functional.pad(packed, (0, 0, 0, 1))
    full = tp2_comm.all_gather(packed, dim=0)[:rows]
    return full[:, :topk].contiguous().view(torch.float32), full[:, topk:].contiguous()


class MistralLatentMoE(nn.Module):
    """The routed and shared paths return separate, model-width updates."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        prefix: str,
        reduce_results: bool = True,
        has_shortcut: bool = True,
        uses_wide_residual: bool = True,
    ) -> None:
        super().__init__()
        quant_config = vllm_config.quant_config
        hidden_size = config.hidden_size
        latent_size = config.moe_latent_size
        num_experts = config.n_routed_experts
        clamp_scale = config.activation_tanh_clamp_scale

        self.shortcut_wide_residual = (
            WideResidualReadout(config.num_residual_streams)
            if uses_wide_residual
            else None
        )
        self.shortcut_norm = (
            RMSNorm(hidden_size, eps=config.rms_norm_eps) if has_shortcut else None
        )
        self.gate = GateLinear(
            hidden_size,
            num_experts,
            out_dtype=torch.float32,
            force_fp32_compute=True,
            prefix=f"{prefix}.gate",
        )
        if (
            current_platform.is_device_capability((11, 5))
            and vllm_config.speculative_config is not None
            and (hidden_size, num_experts) == (3072, 512)
            and type(self.gate.quant_method) is UnquantizedLinearMethod
            and self.gate.weight.dtype == torch.float32
            and not envs.VLLM_BATCH_INVARIANT
        ):
            # GateLinear runs the FP32 router through its quant method here.
            from vllm.models.mistral.mistral5.amd.router_gfx1151 import (
                Gfx1151RouterMethod,
            )

            self.gate.quant_method = Gfx1151RouterMethod()
        self.router_biases = (
            nn.Parameter(torch.empty(num_experts, dtype=torch.float32))
            if getattr(config, "use_load_balancing_bias", True)
            else None
        )
        self.routed_expert_down_proj = ReplicatedLinear(
            hidden_size,
            latent_size,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.routed_expert_down_proj",
        )
        self.routed_expert_norm = RMSNorm(latent_size, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = ReplicatedLinear(
            latent_size,
            hidden_size,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.routed_expert_up_proj",
        )

        scoring = getattr(config, "scoring_func", "sigmoid")
        routed_scale = getattr(config, "routed_scaling_factor", 1.0)
        bias_space = getattr(config, "router_bias_space", "logit")
        if scoring == "sigmoid":
            score_bias = None
            custom_router = partial(
                sigmoid_bias_routing,
                router_biases=self.router_biases,
                routed_scale=routed_scale,
                bias_space=bias_space,
            )
        else:
            if bias_space != "score":
                raise ValueError(f"{bias_space=} requires sigmoid routing")
            score_bias, custom_router = self.router_biases, None

        # On gfx1201 at TP2, one all-reduce carries the routed latent and the
        # shared output instead of one each.
        parallel = vllm_config.parallel_config
        self.merge_reductions = (
            current_platform.is_rocm()
            and reduce_results
            and parallel.tensor_parallel_size == 2
            and parallel.data_parallel_size == 1
            and not parallel.enable_expert_parallel
        )
        if self.merge_reductions:
            from vllm.platforms.rocm import on_gfx1201

            self.merge_reductions = on_gfx1201()
        self.experts = FusedMoEFactory(
            num_experts=num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=latent_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=getattr(config, "norm_topk_prob", True),
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            scoring_func=scoring,
            routed_scaling_factor=routed_scale,
            e_score_correction_bias=score_bias,
            custom_routing_function=custom_router,
            activation=MoEActivation.CLAMPED_RELU2_NO_MUL.value,
            activation_clamped_relu2_limit=clamp_scale,
            ckpt_names=("w1", "w2", None),
            routed_scale_mode=RoutedScaleMode.ROUTER,
            router_logits_dtype=torch.float32,
            # The latent norm is nonlinear; it must see the sum of all TP shards.
            reduce_results=not self.merge_reductions,
        )
        self.merge_reductions = (
            self.merge_reductions and self.experts.moe_config.skip_final_all_reduce
        )
        if self.merge_reductions:
            tp2_comm.install()
        # With merged reductions, the two ranks split the gate and routing of
        # NemoChonk-Nano prefill batches (see _tp2_route).
        self.tp2_router = (
            self.merge_reductions
            and custom_router is not None
            and (hidden_size, num_experts, config.num_experts_per_tok)
            == (3072, 512, 10)
            and parallel.prefill_context_parallel_size == 1
            and not self.experts.routed_experts.quant_method.is_monolithic
            and isinstance(self.experts.router, CustomRoutingRouter)
        )
        # Routing that warmup_gfx1201 compiles before serving.
        self.warm_route = None
        if self.tp2_router:
            self.experts.router.custom_routing_function = partial(
                _tp2_route, gate=self.gate, route=custom_router
            )
            self.warm_route = partial(
                warmup_gfx1201.warm_route,
                custom_router,
                num_experts,
                config.num_experts_per_tok,
            )
        # With merged reductions, decode steps of the wide-residual layers run
        # the routed experts beside the mixer (see moe_overlap_gfx1201). BF16
        # experts would share the mixer's workspace, so only MXFP4 forks.
        self.overlap = (
            self.merge_reductions
            and has_shortcut
            and uses_wide_residual
            and not parallel.use_ubatching
            and parallel.prefill_context_parallel_size == 1
            and not isinstance(
                self.experts.routed_experts.quant_method, UnquantizedFusedMoEMethod
            )
        )
        if self.overlap:
            self.latent_size = latent_size
            self.name = prefix
            layers = vllm_config.compilation_config.static_forward_context
            if prefix in layers:
                raise ValueError(f"Duplicate layer name: {prefix}")
            layers[prefix] = self
            self.side = aux_stream()
            self.start, self.done = torch.cuda.Event(), torch.cuda.Event()
        self.shared_experts = ClampedReLU2FeedForward(
            hidden_size=hidden_size,
            intermediate_size=config.moe_intermediate_size * config.n_shared_experts,
            clamp_scale=clamp_scale,
            quant_config=quant_config,
            prefix=f"{prefix}.shared_experts",
            reduce_results=reduce_results and not self.merge_reductions,
        )

    def local_route(
        self,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
    ) -> torch.Tensor:
        """Routed experts' latent output, unreduced with merged reductions."""
        if self.tp2_router:
            # _tp2_route applies the gate inside the MoE op.
            router_logits = router_input
        else:
            router_logits, _ = self.gate(router_input)
        routed_input, _ = self.routed_expert_down_proj(down_proj_input)
        return self.experts(routed_input, router_logits)

    def fork(self, shortcut: torch.Tensor) -> torch.Tensor:
        """Start the routed experts on `shortcut`; pass the result as `local`."""
        return overlap_ops.fork(self, shortcut)

    def forward(
        self,
        ffn_input: torch.Tensor | QuantizedActivation,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
        local: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if local is None:
            routed = self.local_route(router_input, down_proj_input)
            shared = self.shared_experts(ffn_input)
        else:
            shared = self.shared_experts(ffn_input)
            overlap_ops.join(self, local)
            routed = local
        if self.merge_reductions:
            merged = tp2_comm.reduce_pair(routed, shared)
            routed = merged[: routed.numel()].view_as(routed)
            shared = merged[routed.numel() :].view_as(shared)
        routed, _ = self.routed_expert_up_proj(self.routed_expert_norm(routed))
        return routed, shared
