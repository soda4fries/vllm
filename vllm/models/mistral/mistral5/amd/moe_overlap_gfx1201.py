# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the latent MoE's routed experts beside the mixer on gfx1201 at TP2.

The routed experts read the pre-attention shortcut, so `fork` starts them on a
side stream before the mixer and `join` waits for them before the merged TP2
reduction. Only decode and verify steps fork; wider steps run the prefill
expert kernels inline. The side stream issues no collectives: the mixer's
reduction runs on the main stream, and the merged MoE reduction after the join.

Every path computes the same values as the serial one.
"""

from typing import TYPE_CHECKING

import torch

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)

if TYPE_CHECKING:
    from vllm.models.mistral.mistral5.amd.moe import MistralLatentMoE

# The decode expert kernels' largest batch (16 sequences with two drafts).
MAX_ROWS = 48


def _layer(name: LayerNameType) -> "MistralLatentMoE":
    return get_forward_context().no_compile_layers[_resolve_layer_name(name)]


def _use_side_stream(rows: int) -> bool:
    # Warm-up runs eagerly. A fork must never cross a piecewise graph boundary.
    return (
        rows <= MAX_ROWS
        and not BreakableCUDAGraphCapture.is_active()
        and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
    )


def _fork(shortcut: torch.Tensor, latent: int, name: LayerNameType) -> torch.Tensor:
    moe = _layer(name)
    if not _use_side_stream(shortcut.shape[0]):
        return moe.local_route(shortcut, shortcut)
    # The join keeps the input live until the side stream finishes.
    moe.start.record()
    with torch.cuda.stream(moe.side):
        moe.start.wait()
        result = moe.local_route(shortcut, shortcut)
        moe.done.record()
    shortcut.record_stream(moe.side)
    return result


def _join_inplace(local: torch.Tensor, name: LayerNameType) -> None:
    # `local` is declared mutated so its consumers follow the side-stream wait.
    if _use_side_stream(local.shape[0]):
        _layer(name).done.wait()
        local.record_stream(torch.cuda.current_stream())


direct_register_custom_op(
    op_name="mistral5_gfx1201_moe_fork",
    op_func=_fork,
    fake_impl=lambda shortcut, latent, name: shortcut.new_empty(
        (shortcut.shape[0], latent)
    ),
)
direct_register_custom_op(
    op_name="mistral5_gfx1201_moe_join_inplace",
    op_func=_join_inplace,
    mutates_args=["local"],
    fake_impl=lambda local, name: None,
)


def fork(moe: "MistralLatentMoE", shortcut: torch.Tensor) -> torch.Tensor:
    return torch.ops.vllm.mistral5_gfx1201_moe_fork(
        shortcut, moe.latent_size, _encode_layer_name(moe.name)
    )


def join(moe: "MistralLatentMoE", local: torch.Tensor) -> None:
    torch.ops.vllm.mistral5_gfx1201_moe_join_inplace(
        local, _encode_layer_name(moe.name)
    )
