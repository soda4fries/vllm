# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`RdnaMxfp8LinearKernel` on gfx1151 and gfx1201 against
`EmulationMxfp8LinearKernel`.

Inputs that fall through to `torch.nn.functional.linear` on the expanded
weight must match emulation bit for bit: both run the same BF16 GEMM on the
same BF16 weight. The FlyDSL
kernels accumulate in FP32 in their own order and round once to BF16, so they
are compared against an FP32 product of the dequantized weight within BF16
rounding (2**-8 relative) plus a worst-case FP32 summation error. On gfx1201
each output row must also be independent of the number of rows.

Run `pytest tests/kernels/quantization/test_rdna_mxfp8_linear.py`.
"""

import copy

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm only", allow_module_level=True)

from vllm.model_executor.kernels.linear.mxfp8.emulation import (  # noqa: E402
    EmulationMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (  # noqa: E402
    Mxfp8LinearLayerConfig,
)
from vllm.model_executor.kernels.linear.mxfp8.rdna import (  # noqa: E402
    RdnaMxfp8LinearKernel,
    _expand,
    _panel_gemm,
    panels,
)
from vllm.model_executor.kernels.linear.mxfp8.rdna_wmma import (  # noqa: E402
    GFX1201_SHAPES,
    flydsl_mxfp8_wmma,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (  # noqa: E402
    _mxfp8_e4m3_quantize_torch,
    dequant_mxfp8_to_bf16,
)
from vllm.platforms.rocm import on_gfx1201  # noqa: E402

pytestmark = pytest.mark.skipif(
    not RdnaMxfp8LinearKernel.is_supported()[0],
    reason=str(RdnaMxfp8LinearKernel.is_supported()[1]),
)

# gfx1151: (N, K) covering each GEMV wave split: N <= 512, K % 4096 == 0, and
# the rest; N >= 3072 also covers the panel copies, N = 12288 their narrower K
# step. gfx1201 implements only its fixed-order shapes.
SHAPES = (
    sorted(GFX1201_SHAPES)
    if on_gfx1201()
    else [(512, 4096), (4096, 3072), (3072, 4096), (1536, 2048), (12288, 3072)]
)
gfx1151_only = pytest.mark.skipif(on_gfx1201(), reason="gfx1151 dispatch")


def _make_layer(n: int, k: int, bias: bool) -> torch.nn.Module:
    weight, weight_scale = _mxfp8_e4m3_quantize_torch(
        torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.05
    )
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(weight_scale, requires_grad=False)
    layer.bias = (
        torch.nn.Parameter(torch.randn(n, device="cuda", dtype=torch.bfloat16))
        if bias
        else None
    )
    return layer


def _run(kernel_cls, layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    layer = copy.deepcopy(layer)
    kernel = kernel_cls(Mxfp8LinearLayerConfig(weight_shape=tuple(layer.weight.shape)))
    kernel.process_weights_after_loading(layer)
    return kernel.apply_weights(layer, x, layer.bias)


def _assert_close_to_fp32(out, x, layer):
    """BF16 rounding of the FP32 product plus worst-case FP32 summation error."""
    w = dequant_mxfp8_to_bf16(layer.weight, layer.weight_scale).float()
    ref = x.float() @ w.T
    if layer.bias is not None:
        ref += layer.bias.float()
    magnitude = x.float().abs() @ w.abs().T
    bound = ref.abs() * 2**-8 + magnitude * x.shape[-1] * 2**-24
    err = (out.float() - ref).abs()
    assert torch.isfinite(out).all()
    assert (err <= bound).all(), (err - bound).max()


@torch.inference_mode()
def test_rdna_mxfp8_expand_matches_dequant():
    layer = _make_layer(1024, 2048, bias=False)
    expected = dequant_mxfp8_to_bf16(layer.weight, layer.weight_scale)
    assert torch.equal(_expand(layer.weight, layer.weight_scale), expected)


@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("num_tokens", [1, 2, 4, 5, 8, 9, 16, 17, 24, 25, 32, 48])
@torch.inference_mode()
def test_rdna_mxfp8_flydsl_matches_reference(n, k, bias, num_tokens):
    torch.manual_seed(0)
    layer = _make_layer(n, k, bias)
    x = torch.randn(num_tokens, k, device="cuda", dtype=torch.bfloat16)
    _assert_close_to_fp32(_run(RdnaMxfp8LinearKernel, layer, x), x, layer)


@pytest.mark.parametrize("num_tokens", [4, 32])
@torch.inference_mode()
def test_rdna_mxfp8_flydsl_extreme_scales(num_tokens):
    """Blocks with E8M0 scales below 10 take the exact decode path."""
    torch.manual_seed(0)
    n, k = SHAPES[0]
    layer = _make_layer(n, k, bias=False)
    layer.weight_scale.data[:, ::3] = torch.randint(
        0, 10, layer.weight_scale[:, ::3].shape, device="cuda", dtype=torch.uint8
    )
    x = torch.randn(num_tokens, k, device="cuda", dtype=torch.bfloat16)
    _assert_close_to_fp32(_run(RdnaMxfp8LinearKernel, layer, x), x, layer)


@gfx1151_only
@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("num_tokens", [49, 300])
@torch.inference_mode()
def test_rdna_mxfp8_expanded_matches_emulation(n, k, bias, num_tokens):
    torch.manual_seed(0)
    layer = _make_layer(n, k, bias)
    x = torch.randn(num_tokens, k, device="cuda", dtype=torch.bfloat16)
    out = _run(RdnaMxfp8LinearKernel, layer, x)
    assert torch.equal(out, _run(EmulationMxfp8LinearKernel, layer, x))


@gfx1151_only
@pytest.mark.parametrize(
    "n,k,num_tokens",
    [(3072, 4096, 2048), (3072, 4096, 2049), (3072, 12288, 2048), (4096, 3072, 4096)],
)
@torch.inference_mode()
def test_rdna_mxfp8_prefill_gemm_matches_reference(n, k, num_tokens):
    """Long bias-free inputs on the tuned (N, K) run the FlyDSL BF16 GEMM."""
    torch.manual_seed(0)
    layer = _make_layer(n, k, bias=False)
    x = torch.randn(num_tokens, k, device="cuda", dtype=torch.bfloat16)
    _assert_close_to_fp32(_run(RdnaMxfp8LinearKernel, layer, x), x, layer)


@gfx1151_only
@pytest.mark.parametrize("n,k", [(4096, 3072), (3072, 4096), (3072, 12288)])
@pytest.mark.parametrize("bias", [False, True])
@torch.inference_mode()
def test_rdna_mxfp8_panel_rows_are_batch_invariant(n, k, bias):
    """Panel WMMA keeps one K order per column for every batch size, and
    through 16 rows it reproduces `_panel_gemm` bit for bit."""
    torch.manual_seed(0)
    layer = _make_layer(n, k, bias)
    x = torch.randn(48, k, device="cuda", dtype=torch.bfloat16)
    # One-hot rows isolate weight decoding from the reduction order.
    x[:4].zero_()
    for i, col in enumerate([0, 15, k // 2, k - 1]):
        x[i, col] = 1
    w, s, b = layer.weight, layer.weight_scale, layer.bias
    pw, ps = panels(w), panels(s)
    full = flydsl_mxfp8_wmma(x, pw, s, b, panel=True)
    expected = _expand(w, s)[:, [0, 15, k // 2, k - 1]].T.float()
    if b is not None:
        expected += b.float()
    assert torch.equal(full[:4], expected.bfloat16())
    for m in range(9, 49):
        assert torch.equal(flydsl_mxfp8_wmma(x[:m], pw, s, b, panel=True), full[:m])
    for m in range(9, 17):
        out = x.new_empty((m, n))
        _panel_gemm[(n // 16,)](x[:m], pw.view(torch.uint8), ps, b, out, m, n, k, 128)
        assert torch.equal(out, full[:m])


@pytest.mark.skipif(not on_gfx1201(), reason="gfx1201 fixed K order")
@pytest.mark.parametrize("n,k", sorted(GFX1201_SHAPES))
@pytest.mark.parametrize("bias", [False, True])
@torch.inference_mode()
def test_rdna_mxfp8_gfx1201_rows_are_batch_invariant(n, k, bias):
    """Up to 48 rows run FlyDSL WMMA, more rows Triton. Both sum each column
    in the same K order, so every row is the same for any number of rows."""
    torch.manual_seed(0)
    layer = _make_layer(n, k, bias)
    x = torch.randn(300, k, device="cuda", dtype=torch.bfloat16)
    # One-hot rows isolate weight decoding from the reduction order.
    x[:4].zero_()
    cols = [0, 15, k // 2, k - 1]
    for i, col in enumerate(cols):
        x[i, col] = 1
    full = _run(RdnaMxfp8LinearKernel, layer, x)
    expected = _expand(layer.weight, layer.weight_scale)[:, cols].T.float()
    if bias:
        expected += layer.bias.float()
    assert torch.equal(full[:4], expected.bfloat16())
    _assert_close_to_fp32(full, x, layer)
    for m in [*range(1, 50), 64]:
        assert torch.equal(_run(RdnaMxfp8LinearKernel, layer, x[:m]), full[:m])


@pytest.mark.skipif(not on_gfx1201(), reason="gfx1201 fixed K order")
@pytest.mark.parametrize(
    "n,k,head",
    [
        (131072, 3072, True),
        (9216, 3072, False),
        (3072, 768, False),
        (768, 3072, False),
        (48, 3072, False),
        (132, 3072, False),
    ],
)
@pytest.mark.parametrize("bias", [False, True])
@torch.inference_mode()
def test_rdna_bf16_gfx1201_rows_are_batch_invariant(n, k, head, bias):
    """BF16 projections: FlyDSL WMMA through 48 rows, Triton beyond, one K
    order. The output head returns FP32."""
    if head and bias:
        pytest.skip("the output head has no bias")
    from vllm.model_executor.kernels.linear.mxfp8.rdna_bf16_wmma import bf16_linear

    torch.manual_seed(0)
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.05
    b = torch.randn(n, device="cuda", dtype=torch.bfloat16) if bias else None
    x = torch.randn(300, k, device="cuda", dtype=torch.bfloat16)
    full = bf16_linear(x, weight, b, head=head)
    assert full.dtype == (torch.float32 if head else torch.bfloat16)
    ref = x.float() @ weight.float().T
    if bias:
        ref += b.float()
    rounding = 0 if head else 2**-8
    bound = ref.abs() * rounding + (x.float().abs() @ weight.float().abs().T) * (
        k * 2**-24
    )
    assert ((full.float() - ref).abs() <= bound).all()
    for m in [*range(1, 50), 64]:
        out = bf16_linear(x[:m], weight, b, head=head)
        assert torch.equal(out, full[:m])
