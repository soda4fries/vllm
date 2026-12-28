# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Overlap the routed experts of the latent MoE with other work on gfx950.

The routed experts read the pre-attention shortcut, so `fork` can start them on
a side stream before attention and `join` waits for them before the latent
norm. Small steps fork at once. TP2 prefill forks late instead: the routed
experts start once the shared experts' GEMMs are enqueued and run beside their
all-reduce, which leaves CUs free for them. TP2 decode also runs the shared
experts on the side stream, beside the routed all-reduce. TP1 prefill pairs
the routed experts with the layer's mixer: a GDP mixer starts them once its
projections are queued, and beside sparse MQA they start at the fork in a
workspace lane of their own.

Every path computes the same values in the same order as the serial one.
"""

from contextlib import nullcontext
from typing import TYPE_CHECKING

import torch

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce
from vllm.distributed.device_communicators.rocm_tp2_all_reduce import (
    leave_cus_free,
)
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.mistral.mistral5.amd import tp1_prefill_fork_gfx950 as tp1_fork
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.worker.workspace import current_workspace_manager, use_workspace_lane

if TYPE_CHECKING:
    from vllm.models.mistral.mistral5.amd.moe import MistralLatentMoE

# Largest steps that fork at once, beside wide-residual attention and beside
# the MTP layer's attention. At TP1 the wide-residual layers fork larger steps,
# up to a full verify batch with one speculative token.
WIDE_ROWS = 32
WIDE_ROWS_TP1 = 64
WIDE_ROWS_TP1_MTP1 = 128
DRAFT_ROWS = 4
# Shared experts on the side stream at TP2 (one MTP verify step).
SHARED_ROWS = 4
# TP2 prefill steps that fork late. 16384 rows of width 3072 is the largest
# message of the TP2 all-reduce.
LATE_ROWS = (4096, 16384)


def tp2_large_all_reduce() -> bool:
    """Whether the TP group's all-reduce is the large gfx950 TP2 kernel."""
    comm = getattr(get_tp_group().device_communicator, "aiter_ar_comm", None)
    return comm is not None and comm.tp2_large is not None


def tp2_eligible(vllm_config: VllmConfig, config) -> bool:
    """TP2 overlaps, measured on the 3072-wide, 512-expert model."""
    p = vllm_config.parallel_config
    return (
        p.tensor_parallel_size == p.world_size_across_dp == 2
        and p.prefill_context_parallel_size == 1
        and vllm_config.model_config.dtype == torch.bfloat16
        and tp2_large_all_reduce()
        and (config.hidden_size, config.moe_latent_size) == (3072, 768)
        and (config.n_routed_experts, config.num_experts_per_tok) == (512, 10)
        and config.moe_intermediate_size == 4096
        and config.n_shared_experts == 1
    )


def max_fork_rows(vllm_config: VllmConfig, uses_wide_residual: bool) -> int:
    """Largest step that forks at once."""
    if not uses_wide_residual:
        return DRAFT_ROWS
    if vllm_config.parallel_config.world_size_across_dp != 1:
        return WIDE_ROWS
    spec = vllm_config.speculative_config
    if spec is not None and spec.num_speculative_tokens == 1:
        return WIDE_ROWS_TP1_MTP1
    return WIDE_ROWS_TP1


def _layer(name: LayerNameType) -> "MistralLatentMoE":
    return get_forward_context().no_compile_layers[_resolve_layer_name(name)]


def _use_side_stream(rows: int, max_rows: int) -> bool:
    # Warm-up runs eagerly. A fork must never cross a piecewise graph boundary.
    return (
        rows <= max_rows
        and not BreakableCUDAGraphCapture.is_active()
        and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
    )


def _use_late_fork(moe: "MistralLatentMoE", rows: int) -> bool:
    return (
        moe.prefill_overlap
        and LATE_ROWS[0] <= rows <= LATE_ROWS[1]
        and not BreakableCUDAGraphCapture.is_active()
        and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
    )


def _use_mixer_fork(moe: "MistralLatentMoE", rows: int) -> bool:
    # Eager prefill only: a GDP mixer starts the experts from its own op.
    return (
        moe.mixer_overlap
        and LATE_ROWS[0] <= rows <= LATE_ROWS[1]
        and not BreakableCUDAGraphCapture.is_active()
        and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
    )


# TP1 prefill experts waiting for their mixer: (shortcut, routed buffer).
_pending: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
_side_lane: int | None = None


def side_lane() -> int:
    """The workspace lane of routed experts that run beside sparse MQA."""
    global _side_lane
    if _side_lane is None:
        _side_lane = current_workspace_manager().add_lane()
    return _side_lane


def start_paired_experts(name: str | None) -> None:
    """Start the routed experts parked for MoE layer `name`, if any.

    A GDP mixer calls this from its op, after its projections.
    """
    if name is None or (entry := _pending.pop(name, None)) is None:
        return
    moe = _layer(name)
    shortcut, local = entry
    lane = nullcontext() if moe.side_lane is None else use_workspace_lane(moe.side_lane)
    moe.start.record()
    with torch.cuda.stream(moe.side), lane:
        moe.start.wait()
        local.copy_(moe.local_route(shortcut, shortcut, moe.norm_in_route))
        moe.done.record()
    shortcut.record_stream(moe.side)
    local.record_stream(moe.side)


def _fork(shortcut: torch.Tensor, latent: int, name: LayerNameType) -> torch.Tensor:
    moe = _layer(name)
    rows = shortcut.shape[0]
    if tp1_fork.active(moe, rows):
        return tp1_fork.park(moe, shortcut)
    if _use_late_fork(moe, rows):
        # The join fills this buffer after the shared reduction is enqueued.
        return shortcut.new_empty((rows, latent))
    if _use_mixer_fork(moe, rows):
        local = shortcut.new_empty((rows, latent))
        _pending[moe.name] = (shortcut, local)
        if moe.side_lane is not None:
            start_paired_experts(moe.name)
        return local
    if not _use_side_stream(rows, moe.overlap_max_rows):
        return moe.local_route(shortcut, shortcut, moe.norm_in_route)
    # The join keeps the input live until the side stream finishes.
    moe.start.record()
    with torch.cuda.stream(moe.side):
        moe.start.wait()
        result = moe.local_route(shortcut, shortcut, moe.norm_in_route)
        moe.done.record()
    shortcut.record_stream(moe.side)
    return result


def _prefill_shared_reduce(shared: torch.Tensor, name: LayerNameType) -> torch.Tensor:
    moe = _layer(name)
    if not _use_late_fork(moe, shared.shape[0]):
        return tensor_model_parallel_all_reduce(shared)
    # The side stream waits for the shared GEMMs, not for their sum.
    moe.start.record()
    with leave_cus_free(shared):
        return tensor_model_parallel_all_reduce(shared)


def _join_inplace(
    local: torch.Tensor,
    shared: torch.Tensor,
    shortcut: torch.Tensor,
    name: LayerNameType,
) -> None:
    # `local` is declared mutated so its consumers follow the side-stream wait.
    moe = _layer(name)
    rows = local.shape[0]
    if tp1_fork.active(moe, rows):
        return tp1_fork.finish(moe, local)
    if _use_late_fork(moe, rows):
        with torch.cuda.stream(moe.side):
            moe.start.wait()
            local.copy_(moe.local_route(shortcut, shortcut, moe.norm_in_route))
            moe.done.record()
        shortcut.record_stream(moe.side)
        local.record_stream(moe.side)
    elif _use_mixer_fork(moe, rows):
        # A no-op unless the mixer did not start them.
        start_paired_experts(moe.name)
    elif not _use_side_stream(rows, moe.overlap_max_rows):
        return
    moe.done.wait()
    local.record_stream(torch.cuda.current_stream())


def _shared_begin(
    local: torch.Tensor,
    data: torch.Tensor,
    scale: torch.Tensor | None,
    name: LayerNameType,
) -> torch.Tensor:
    moe = _layer(name)
    # The fused wide-residual read is the only producer of quantized input.
    x = (
        data
        if scale is None
        else QuantizedActivation(data, scale, torch.bfloat16, data.shape, kMxfp8Dynamic)
    )
    if not _use_side_stream(local.shape[0], SHARED_ROWS):
        shared = moe.shared_experts(x)
        if moe.prefill_overlap:
            return _prefill_shared_reduce(shared, name)
        return tensor_model_parallel_all_reduce(shared)
    # `local` orders this launch after the routed fork, whose done event
    # precedes these GEMMs on the side stream.
    moe.shared_start.record()
    with torch.cuda.stream(moe.side):
        moe.shared_start.wait()
        shared = moe.shared_experts(x)
        moe.shared_done.record()
    data.record_stream(moe.side)
    if scale is not None:
        scale.record_stream(moe.side)
    return shared


def _shared_finish(
    shared: torch.Tensor,
    routed: torch.Tensor,
    data: torch.Tensor,
    scale: torch.Tensor | None,
    name: LayerNameType,
) -> torch.Tensor:
    # `routed` orders both reductions on the main stream; `data` and `scale`
    # stay live until the wait.
    if _use_side_stream(routed.shape[0], SHARED_ROWS):
        _layer(name).shared_done.wait()
        shared.record_stream(torch.cuda.current_stream())
        return tensor_model_parallel_all_reduce(shared)
    # Already reduced. A functional op returns fresh storage.
    return shared.clone()


direct_register_custom_op(
    op_name="mistral5_moe_fork",
    op_func=_fork,
    fake_impl=lambda shortcut, latent, name: shortcut.new_empty(
        (shortcut.shape[0], latent)
    ),
)
direct_register_custom_op(
    op_name="mistral5_moe_join_inplace",
    op_func=_join_inplace,
    mutates_args=["local"],
    fake_impl=lambda local, shared, shortcut, name: None,
)
direct_register_custom_op(
    op_name="mistral5_moe_shared_begin",
    op_func=_shared_begin,
    fake_impl=lambda local, data, scale, name: local.new_empty((local.shape[0], 3072)),
)
direct_register_custom_op(
    op_name="mistral5_moe_shared_finish",
    op_func=_shared_finish,
    fake_impl=lambda shared, routed, data, scale, name: torch.empty_like(shared),
)


def fork(moe: "MistralLatentMoE", shortcut: torch.Tensor) -> torch.Tensor:
    return torch.ops.vllm.mistral5_moe_fork(
        shortcut, moe.latent_size, _encode_layer_name(moe.name)
    )


def join(
    moe: "MistralLatentMoE",
    local: torch.Tensor,
    shared: torch.Tensor,
    shortcut: torch.Tensor,
) -> None:
    torch.ops.vllm.mistral5_moe_join_inplace(
        local, shared, shortcut, _encode_layer_name(moe.name)
    )


def overlap_shared(
    moe: "MistralLatentMoE",
    ffn_input: torch.Tensor | QuantizedActivation,
    shortcut: torch.Tensor,
    local: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(ffn_input, QuantizedActivation):
        data, scale = ffn_input.data, ffn_input.scale
    else:
        data, scale = ffn_input, None
    name = _encode_layer_name(moe.name)
    shared = torch.ops.vllm.mistral5_moe_shared_begin(local, data, scale, name)
    join(moe, local, shared, shortcut)
    # The routed reduction and latent RMSNorm stay visible to AITER's fusion.
    routed = tensor_model_parallel_all_reduce(local)
    routed, _ = moe.routed_expert_up_proj(moe.routed_expert_norm(routed))
    shared = torch.ops.vllm.mistral5_moe_shared_finish(
        shared, routed, data, scale, name
    )
    return routed, shared
