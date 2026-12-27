# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP1 Strix MXFP8 GDP input projection. One shared wide scratch when enabled."""

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.utils.torch_utils import direct_register_custom_op

from .rdna_decode import GFX1151

logger = init_logger(__name__)
_WIDTHS = (3072, 9216, 4608, 1536)
_N, _K = sum(_WIDTHS), 3072
# A panel is cheaper than decoding B in every workgroup at the wide widths.
_WIDE_EXPAND_MIN = 2048


def wide_gdp_cache_layers(opts: dict) -> int | None:
    """None disables wide GDP. Zero enables it without persistent panels."""
    enabled = opts.get("wide_gdp", False)
    layers = opts.get("wide_gdp_cache_layers", 0)
    if envs.is_set("VLLM_ROCM_ML5_MX8_WIDE_GDP"):
        enabled = envs.VLLM_ROCM_ML5_MX8_WIDE_GDP
    if envs.is_set("VLLM_ROCM_ML5_MX8_WIDE_GDP_CACHE_LAYERS"):
        layers = envs.VLLM_ROCM_ML5_MX8_WIDE_GDP_CACHE_LAYERS
    if type(enabled) is not bool or type(layers) is not int:
        raise ValueError("Expected a wide GDP boolean and integer cache size")
    return layers if enabled else None


def gdp_backend(m: int, wide_gdp: bool | None = None) -> str:
    if not 0 <= m <= 8192:
        raise ValueError("Expected a Strix GDP batch of at most 8192 rows")
    if m == 0:
        return "empty"
    if m <= 5:
        return "exact_gemv"
    if m <= 48:
        return "exact_wmma"
    if wide_gdp is None:
        wide_gdp = envs.VLLM_ROCM_ML5_MX8_WIDE_GDP
    if wide_gdp:
        # Byte-identical to the released BF16 GEMM at every M >= 2048.
        return "wide_expand" if m >= _WIDE_EXPAND_MIN else "wide_fused"
    return "triton_packed_wmma"


def _check_layout(x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor) -> None:
    if x.dtype != torch.bfloat16 or x.shape[-1] != _K or x.device != weight.device:
        raise ValueError("Expected BF16 GDP activations on the weight device")
    for tensor, shape, dtype in (
        (weight, (_N, _K), torch.float8_e4m3fn),
        (scales, (_N, _K // 32), torch.uint8),
    ):
        if (
            tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != weight.device
            or not tensor.is_contiguous()
            or tensor.storage_offset()
            or tensor.untyped_storage().nbytes() != tensor.nbytes
        ):
            raise ValueError(f"Expected compact GDP storage {shape} {dtype}")


def validate_scales(weight: torch.Tensor, scales: torch.Tensor) -> None:
    from vllm.model_executor.kernels.linear.mxfp8.rdna_mx8_exact import scales_exact

    if not scales_exact(weight, scales):
        raise ValueError("GDP weights outside the exact packed decode range")


def warm_wide(weight: torch.Tensor, scales: torch.Tensor) -> None:
    """Compile both wide kernels at load so no timed request JITs them."""
    if weight.shape != (_N, _K):
        return
    # The panel kernel specializes on whether the final 128-row tile is partial.
    for m in (49, _WIDE_EXPAND_MIN, _WIDE_EXPAND_MIN + 1):
        x = torch.zeros((m, _K), device=weight.device, dtype=torch.bfloat16)
        expected = "wide_fused" if m < _WIDE_EXPAND_MIN else "wide_expand"
        if gdp_backend(m, wide_gdp=True) != expected:
            raise RuntimeError("Unexpected wide GDP dispatch")
        _project(x, weight, scales, wide_gdp=True)
    torch.accelerator.synchronize(weight.device)


def _fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    panel: torch.Tensor | None = None,
    wide_gdp: bool | None = None,
) -> torch.Tensor:
    _check_layout(x, weight, scales)
    return x.new_empty((*x.shape[:-1], _N))


def _project(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    panel: torch.Tensor | None = None,
    wide_gdp: bool | None = None,
) -> torch.Tensor:
    if not GFX1151 or envs.VLLM_BATCH_INVARIANT:
        raise RuntimeError("Packed GDP requires non-invariant gfx1151")
    _check_layout(x, weight, scales)
    backend = gdp_backend(x.numel() // _K, wide_gdp)
    if backend == "empty":
        return _fake(x, weight, scales)
    if backend in ("exact_gemv", "exact_wmma"):
        from vllm.model_executor.kernels.linear.mxfp8.rdna_mx8_exact import (
            rdna_mx8_linear,
        )

        y = rdna_mx8_linear(x, weight, scales, head=False)
    else:
        from vllm.model_executor.kernels.linear.mxfp8.rdna import _wide_wmma

        flat = x.reshape(-1, _K).contiguous()
        y = None
        if backend in ("wide_expand", "wide_fused"):
            from vllm.model_executor.kernels.linear.mxfp8 import rdna_mx8_wide as wide
        if backend == "wide_expand":
            if panel is None:
                y = wide.expand_then_dense(flat, weight, scales)
            else:
                if (
                    panel.device != weight.device
                    or panel.dtype != torch.bfloat16
                    or panel.shape != weight.shape
                    or not panel.is_contiguous()
                    or panel.storage_offset()
                ):
                    raise ValueError("Invalid cached Strix GDP panel")
                y = wide.panel_gemm(flat, panel)
                backend = "wide_cached"
        elif backend == "wide_fused":
            y = wide.strix_mx8_wide(flat, weight, scales)
        if y is None:
            # Same 8-way rotation as the 3072-wide row-major decoder. No split scratch.
            y = _wide_wmma(flat, weight, scales, None, False, 8, 1)
        y = y.view(*x.shape[:-1], _N)
    if y is None or y.dtype != torch.bfloat16 or y.shape != (*x.shape[:-1], _N):
        raise RuntimeError(f"Packed GDP projection failed in {backend}")
    logger.info_once("Strix MX8 GDP M=%d %s", x.shape[0], backend)
    return y


direct_register_custom_op(
    op_name="ml5_strix_mx8_gdp", op_func=_project, fake_impl=_fake, dispatch_key="CUDA"
)


def _fake_head(
    x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], 262144), dtype=torch.float32)


def _target(
    x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    from vllm.model_executor.kernels.linear.mxfp8.rdna_mx8_exact import rdna_mx8_linear

    if not GFX1151 or x.dtype != torch.bfloat16 or weight.shape != (262144, 3072):
        raise ValueError("Wrong Strix target")
    m = x.numel() // 3072
    if not m:
        return _fake_head(x, weight, scales)
    if m <= 48:
        out = rdna_mx8_linear(x, weight, scales, head=True)
        backend = "gemv" if m <= 4 else "wmma" if m <= 32 else "dense_order_wmma"
    else:
        from .dense_mx8 import load_projection

        out = load_projection()(
            x, weight, scales, arch="gfx1151", out_dtype=torch.float32
        )
        backend = "packed_triton"
    if out is None or out.dtype != torch.float32:
        raise RuntimeError("Strix packed target declined")
    logger.info_once("Strix MX8 head M=%d %s", m, backend)
    return out


direct_register_custom_op(
    op_name="ml5_strix_mx8_target",
    op_func=_target,
    fake_impl=_fake_head,
    dispatch_key="CUDA",
)


def strix_projection(*, wide_gdp: bool | None = None):
    """Use the packed Strix projections and preserve the original draft source."""

    def project(x, weight, scales, *, arch, out_dtype):
        if arch != "gfx1151":
            raise ValueError("Expected Strix TP1")
        if out_dtype == torch.float32 and weight.shape == (262144, _K):
            return torch.ops.vllm.ml5_strix_mx8_target(x, weight, scales)
        if out_dtype != torch.bfloat16 or weight.shape != (_N, _K):
            raise ValueError("Unexpected Strix MX8 projection")
        return torch.ops.vllm.ml5_strix_mx8_gdp(x, weight, scales, wide_gdp=wide_gdp)

    return project
