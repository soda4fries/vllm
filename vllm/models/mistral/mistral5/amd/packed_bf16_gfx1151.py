# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lossless 12-bit copies of Mistral 5's BF16 projections for gfx1151 decode.

Small batches are bound by weight reads, and BF16 weights rarely use all eight
exponent bits within a block. The bf16x12 format stores each 64-value block's
largest exponent E once and, per value, the sign and mantissa byte and a 4-bit
offset from E, so a copy is 1.5 bytes per value plus one byte per block. Each
lane's 12-byte record holds eight sign/mantissa bytes and one dword with the
offsets of pair j at bits 4j and 16 + 4j. A block with an offset above 15 or
with E = 255 is escaped: E reads 255 and the record's dword is the index of the
raw block in the dense weight, which stays in place for prefill and for every
batch the packed kernels do not take.
"""

import torch

from vllm import envs
from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.utils import (
    lmhead_skinny_guard_permits,
    rocm_unquantized_gemm_fake,
    rocm_unquantized_gemm_impl,
)
from vllm.utils.torch_utils import direct_register_custom_op

BLOCK = 64
_RAW = 0xFF
_NIB_SHIFT = [4 * (i // 2) + 16 * (i % 2) for i in range(8)]
# Row counts at which hipBLASLt runs these (rows, K, row stride) weights with
# the order of the packed WMMA kernel. wvSplitK takes 1 to 5 rows unless the
# skinny GEMM weight cap sends them to hipBLASLt.
_WMMA_ROWS = {
    (18432, 3072, 3136): range(2, 49),
    (3072, 1536, 1536): range(6, 33),
    (3072, 768, 768): range(6, 17),
}


def encode(
    w: torch.Tensor, out: tuple[torch.Tensor, torch.Tensor] | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack BF16 `w` [N, K] with block-aligned rows into records p0 [N, 3K/2]
    and block exponents e [N, K/64], both uint8, writing into `out` if given."""
    rows, k = w.shape
    assert w.dtype == torch.bfloat16 and k % BLOCK == 0
    assert w.stride(1) == 1 and w.stride(0) % BLOCK == 0
    if out is None:
        p0 = w.new_empty((rows, k * 3 // 2), dtype=torch.uint8)
        e = w.new_empty((rows, k // BLOCK), dtype=torch.uint8)
    else:
        p0, e = out
    shifts = torch.tensor(_NIB_SHIFT, dtype=torch.int32, device=w.device)
    stride = w.stride(0) // BLOCK
    for start in range(0, rows, 4096):
        stop = min(rows, start + 4096)
        u = w[start:stop].contiguous().view(torch.int16).view(-1, BLOCK)
        ex = (u >> 7) & 255
        base = ex.amax(-1)
        d = base[:, None] - ex
        raw = (d.amax(-1) > 15) | (base == _RAW)
        sm = ((u >> 8) & 128) | (u & 127)
        dw = ((d.view(-1, BLOCK // 8, 8) & 15) << shifts).sum(-1, dtype=torch.int32)
        # Escaped blocks index their raw values in the dense weight.
        idx = torch.arange(
            start * stride, stop * stride, dtype=torch.int32, device=w.device
        )
        idx = idx.view(-1, stride)[:, : k // BLOCK].reshape(-1)
        dw = torch.where(raw[:, None], idx[:, None], dw)
        sm.masked_fill_(raw[:, None], 0)
        rec = p0[start:stop].view(-1, 12)
        rec[:, :8] = sm.view(-1, 8)
        rec[:, 8:] = dw.view(torch.uint8).view(-1, 4)
        e[start:stop] = base.masked_fill(raw, _RAW).view(-1, k // BLOCK)
    return p0, e


def _escapes(w: torch.Tensor) -> torch.Tensor:
    """The dense weight as the int16 blocks that escaped records index."""
    blocks = ((w.shape[0] - 1) * w.stride(0) + w.shape[1]) // BLOCK
    return w.view(torch.int16).as_strided((blocks, BLOCK), (BLOCK, 1))


def decode(w: torch.Tensor, p0: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """Reference decoder of `encode(w)`."""
    rows, blocks = e.shape
    rec = p0.view(rows, blocks, BLOCK // 8, 12)
    sm = rec[..., :8].reshape(rows, blocks, BLOCK).int()
    dw = rec[..., 8:].contiguous().view(torch.int32)
    shifts = torch.tensor(_NIB_SHIFT, dtype=torch.int32, device=sm.device)
    d = ((dw >> shifts) & 15).reshape_as(sm)
    bits = (((sm & 128) << 8) | ((e[..., None].int() - d) << 7) | (sm & 127)).short()
    raw = e == _RAW
    bits[raw] = _escapes(w)[dw[..., 0, 0][raw].long()]
    return bits.view(rows, -1).view(torch.bfloat16)


def _packable(w: torch.Tensor) -> bool:
    n, k = w.shape
    return (
        w.dtype == torch.bfloat16
        and k in (768, 1536, 3072)
        and n > 8
        and n % 16 == 0
        and w.stride(1) == 1
        and w.stride(0) % BLOCK == 0
        and n * w.stride(0) * 2 < 2**31
    )


def _packed_linear(
    x: torch.Tensor, weight: torch.Tensor, p0: torch.Tensor, e: torch.Tensor
) -> torch.Tensor:
    from vllm.models.mistral.mistral5.amd.packed_bf16_kernels_gfx1151 import (
        packed_gemm,
    )

    n, k = weight.shape
    rows = x.numel() // k
    # Take the batches whose dense GEMM the packed kernels reproduce.
    if 0 < rows <= 5 and lmhead_skinny_guard_permits(weight, rows):
        split_k = True
    elif rows in _WMMA_ROWS.get((n, k, weight.stride(0)), ()):
        split_k = False
    else:
        return rocm_unquantized_gemm_impl(x, weight)
    y = packed_gemm(x.reshape(rows, k), p0, e, _escapes(weight), split_k=split_k)
    return y.view(*x.shape[:-1], n)


direct_register_custom_op(
    op_name="mistral5_packed_bf16_linear",
    op_func=_packed_linear,
    fake_impl=lambda x, weight, p0, e: rocm_unquantized_gemm_fake(x, weight),
)


class PackedBF16LinearMethod(UnquantizedLinearMethod):
    """Unquantized linear that also keeps a bf16x12 copy of its weight for the
    batches whose wvSplitK or hipBLASLt result the packed kernels reproduce."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        w = layer.weight.data
        if not _packable(w):
            layer.packed_bf16 = None
            return
        # A reload writes into the existing copy, so graph addresses survive.
        layer.packed_bf16 = encode(w, layer.packed_bf16)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is not None or layer.packed_bf16 is None:
            return super().apply(layer, x, bias)
        return torch.ops.vllm.mistral5_packed_bf16_linear(
            x, layer.weight, *layer.packed_bf16
        )


def use_packed_bf16_gemms(vllm_config: VllmConfig, model: torch.nn.Module) -> None:
    """Give `model`'s bias-free BF16 projections bf16x12 decode copies on gfx1151.

    Only where the dense path is `rocm_unquantized_gemm_impl` with skinny GEMMs,
    whose reduction orders the packed kernels follow.
    """
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm
    from vllm.platforms import current_platform

    if not (
        current_platform.is_rocm()
        and current_platform.is_device_capability((11, 5))
        and envs.VLLM_ROCM_USE_SKINNY_GEMM
        and not envs.VLLM_BATCH_INVARIANT
        and not rocm_aiter_ops.is_tgemm_enabled()
        and vllm_config.lora_config is None
    ):
        return
    for module in model.modules():
        method = getattr(module, "quant_method", None)
        if (
            isinstance(module, LinearBase)
            and type(method) is UnquantizedLinearMethod
            and method._gemm_impl is rocm_unquantized_gemm
            and module.bias is None
            and module.params_dtype == torch.bfloat16
            and _packable(module.weight)
        ):
            module.quant_method = PackedBF16LinearMethod()
            module.packed_bf16 = None
