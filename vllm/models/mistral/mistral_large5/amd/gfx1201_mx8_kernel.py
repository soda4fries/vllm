# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""R9700 TP2 packed projection boundary for dynamic token counts."""

from importlib import import_module

import torch

from vllm.utils.torch_utils import direct_register_custom_op

HEAD_ROWS = 131072
GDP_ROWS = 9216
K_LOCAL = 3072


def check_shape(n: int, k: int, head: bool) -> None:
    if k % 1024:
        raise ValueError(f"gfx1201 W8A16 requires K % 1024 == 0, got {k}")
    if k != K_LOCAL or n != (HEAD_ROWS if head else GDP_ROWS):
        raise ValueError(f"Unexpected gfx1201 TP2 shard {n}x{k}, head={head}")


def _exact():
    # The RDNA kernel is delivered separately by the kernel owner.
    return import_module("vllm.model_executor.kernels.linear.mxfp8.rdna_mx8_exact")


def validate_scales(weight, scales):
    check = _exact().scales_exact
    for q, s in zip(weight.split(4096), scales.split(4096), strict=True):
        if not check(q, s):
            raise ValueError("Scale outside the exact RDNA decoder range")


def _output(x, weight, scales, head, exact):
    return x.new_empty(
        (x.shape[0], weight.shape[0]), dtype=torch.float32 if head else torch.bfloat16
    )


def _launch(
    x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor, head: bool, exact: bool
) -> torch.Tensor:
    n, k = weight.shape
    check_shape(n, k, head)
    if (
        x.ndim != 2
        or x.shape[1] != k
        or scales.shape != (n, k // 32)
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.float8_e4m3fn
        or scales.dtype != torch.uint8
        or x.device != weight.device
        or scales.device != x.device
    ):
        raise ValueError("Invalid R9700 W8A16 operands")
    if x.shape[0] == 0:
        return _output(x, weight, scales, head, exact)
    if exact:
        if x.shape[0] * n >= 2**31:
            raise ValueError("Use smaller logits chunks for RDNA int32 offsets")
        if not head:
            from vllm.model_executor.kernels.linear.mxfp8 import rdna

            m = x.shape[0]
            if (
                rdna._use_decode_wmma(m)
                and (panel := rdna._decode_panel(weight, m)) is not None
            ):
                return panel(x)
        out = _exact().rdna_mx8_linear(x, weight, scales, head=head)
        if out is None:
            raise ValueError("Exact R9700 projection declined the requested shape")
        return out
    from .dense_mx8 import load_projection

    return load_projection()(
        x,
        weight,
        scales,
        arch="gfx1201",
        out_dtype=torch.float32 if head else torch.bfloat16,
    )


direct_register_custom_op("ml5_gfx1201_mx8", _launch, fake_impl=_output)


def project(x, weight, scales, *, arch, out_dtype, exact):
    if arch != "gfx1201" or out_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Invalid R9700 projection")
    return torch.ops.vllm.ml5_gfx1201_mx8(
        x, weight, scales, out_dtype == torch.float32, exact
    )
