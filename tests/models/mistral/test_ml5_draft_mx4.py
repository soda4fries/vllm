# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 weights for the dense layers of the ML5 MTP draft on gfx1151."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm import envs
from vllm.model_executor.kernels.linear.mxfp8.rdna import RdnaMxfp8LinearKernel
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
    dequantize_mxfp4_e8m0,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    dequant_mxfp8_to_bf16,
)
from vllm.models.mistral.mistral_large5.amd import draft_mx4
from vllm.models.mistral.mistral_large5.amd.rdna_decode import GFX1151

SHAPES = {"qkv": (4608, 3072), "o_w2": (3072, 4096), "w1": (4096, 3072)}
gfx1151 = pytest.mark.skipif(not GFX1151, reason="gfx1151 kernels")


def test_off_by_default():
    assert envs.VLLM_ROCM_ML5_DRAFT_MX4 is False


def test_every_code_and_scale_survives_the_mxfp8_storage():
    codes = torch.arange(256, dtype=torch.uint8).view(16, 16).repeat(233, 1)
    scales = torch.arange(8, 241, dtype=torch.uint8).repeat_interleave(16)[:, None]
    want = dequantize_mxfp4_e8m0(codes, scales, torch.bfloat16)
    got = dequant_mxfp8_to_bf16(draft_mx4.mx4_as_mxfp8(codes), scales)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


def _model(kernel):
    def linear():
        return SimpleNamespace(quant_method=SimpleNamespace(kernel=kernel), bias=None)

    shared = SimpleNamespace(w1=linear(), w2=linear())
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(qkv_proj=linear(), o_proj=linear()),
        mlp=SimpleNamespace(shared_experts=shared),
    )
    return SimpleNamespace(eagle_linear=linear(), layers={"40": layer})


def test_install_rejects_other_devices_and_kernels(monkeypatch):
    monkeypatch.setattr(draft_mx4, "GFX1151", False)
    with pytest.raises(ValueError, match="gfx1151"):
        draft_mx4.install(_model(None), 1)
    monkeypatch.setattr(draft_mx4, "GFX1151", True)
    with pytest.raises(ValueError, match="TP1"):
        draft_mx4.install(_model(None), 2)
    with pytest.raises(ValueError, match="qkv_proj"):
        draft_mx4.install(_model(None), 1)


def test_the_input_projection_stays_mxfp8(monkeypatch):
    config = SimpleNamespace(weight_shape=(1024, 1024), bmm_batch_size=None)
    kernel = object.__new__(RdnaMxfp8LinearKernel)
    kernel.config = config
    monkeypatch.setattr(draft_mx4, "GFX1151", True)
    monkeypatch.setattr(RdnaMxfp8LinearKernel, "is_supported", lambda *_: (True, None))
    model = _model(kernel)
    draft_mx4.install(model, 1)
    changed = {
        name
        for name, linear in draft_mx4.draft_linears(model).items()
        if type(linear.quant_method.kernel) is draft_mx4.RdnaDraftMx4Kernel
    }
    assert changed == set(draft_mx4.draft_linears(model)) - {"eagle_linear"}


def _layer(n, k, seed):
    g = torch.Generator("cuda").manual_seed(seed)
    layer = nn.Module()
    block = torch.randint(100, 127, (n, k // 32), device="cuda", generator=g)
    values = torch.randn((n, k), device="cuda", generator=g).clamp(-4, 4) * 100
    layer.weight = nn.Parameter(values.to(torch.float8_e4m3fn), requires_grad=False)
    layer.weight_scale = nn.Parameter(block.to(torch.uint8), requires_grad=False)
    kernel = object.__new__(draft_mx4.RdnaDraftMx4Kernel)
    kernel.process_weights_after_loading(layer)
    return kernel, layer


@gfx1151
@pytest.mark.parametrize("name", SHAPES)
def test_four_bit_kernel_matches_the_released_kernel_on_the_same_values(name):
    n, k = SHAPES[name]
    kernel, layer = _layer(n, k, seed=n + k)
    for rows in range(1, draft_mx4.GEMV_ROWS + 2):
        x = torch.randn((rows, k), device="cuda").to(torch.bfloat16)
        got = kernel.apply_weights(layer, x)
        want = RdnaMxfp8LinearKernel.apply_weights(kernel, layer, x)
        assert torch.equal(got.view(torch.int16), want.view(torch.int16)), rows


@gfx1151
def test_fused_activation_matches_the_separate_one():
    n, k = SHAPES["w1"]
    kernel, layer = _layer(n, k, seed=5)
    for rows in (1, 4, 7, 8, 33):
        x = torch.randn((rows, k), device="cuda").to(torch.bfloat16)
        want = draft_mx4.clamped_relu2(kernel.apply_weights(layer, x), 16.0)
        got = kernel.apply_weights(layer, x, relu2_clamp=16.0)
        assert torch.equal(got.view(torch.int16), want.view(torch.int16)), rows
