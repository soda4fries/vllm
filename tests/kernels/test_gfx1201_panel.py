# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx1201 decode panels must return the bits of the kernels they replace."""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("needs gfx1201", allow_module_level=True)
from vllm.platforms.rocm import on_gfx1201

if not on_gfx1201():
    pytest.skip("needs gfx1201", allow_module_level=True)

from vllm.model_executor.kernels.linear.mxfp4.rdna_mx4_exact import rdna_mx4_linear
from vllm.model_executor.kernels.linear.mxfp8 import rdna_panel_gfx1201 as panels
from vllm.model_executor.kernels.linear.mxfp8.rdna_bf16_wmma import bf16_linear
from vllm.model_executor.kernels.linear.mxfp8.rdna_mx8_exact import rdna_mx8_linear
from vllm.model_executor.kernels.linear.mxfp8.rdna_wmma import flydsl_mxfp8_wmma

GDP = (9216, 3072)
MXFP8 = [(2048, 3072), (2560, 3072), (3072, 2048)]
BF16 = [(768, 3072), (3072, 768)]
E2M3 = [i / 8 for i in range(8)] + [
    2.0**e * (1 + i / 8) for e in range(3) for i in range(8)
]


def _case(shape, bits, gen):
    """(released kernel, uint8 codes, scales) with every code in every weight."""
    n, k = shape
    codes = torch.arange(n * k, device="cuda") % (1 << bits)
    codes = codes[torch.randperm(n * k, device="cuda", generator=gen)]
    codes = codes.view(n, k).to(torch.uint8)
    scales = torch.randint(100, 140, (n, k // 32), device="cuda", generator=gen)
    scales = scales.to(torch.uint8)
    if bits == 4:
        packed = codes[:, ::2] | (codes[:, 1::2] << 4)
        return (
            lambda x: rdna_mx4_linear(x, packed, scales, decode_graph=True),
            codes,
            scales,
        )
    if bits == 8:
        codes[(codes & 127) == 127] = 0  # NaN
        codes[:, :32], scales[:, 0] = 0, 0  # the scale of zeros does not matter
        weight = codes.view(torch.float8_e4m3fn)
        if shape == GDP:
            return (
                lambda x: rdna_mx8_linear(
                    x, weight, scales, head=False, decode_graph=True
                ),
                codes,
                scales,
            )
        return lambda x: flydsl_mxfp8_wmma(x, weight, scales), codes, scales
    grid = torch.tensor(E2M3, device="cuda")
    values = torch.cat((grid, -grid))[codes.int()]
    if shape in MXFP8:
        weight = values.to(torch.float8_e4m3fn)
        return lambda x: flydsl_mxfp8_wmma(x, weight, scales), codes, scales
    unit = torch.exp2(scales.float() - 127).repeat_interleave(32, 1)
    weight = (values * unit).bfloat16()
    return lambda x: bf16_linear(x, weight), codes, scales


@pytest.mark.parametrize(
    "shape,bits",
    [(GDP, 4), (GDP, 8)]
    + [(shape, 6) for shape in MXFP8 + BF16]
    + [(shape, 8) for shape in MXFP8],
)
def test_panel_matches_released_kernel(shape, bits):
    gen = torch.Generator("cuda").manual_seed(sum(shape) + bits)
    released, codes, scales = _case(shape, bits, gen)
    owner = codes.clone()
    panel = panels.register(owner, codes, scales, bits)
    for rows in range(1, panels.MAX_ROWS + 1):
        x = torch.randn((rows, shape[1]), device="cuda", generator=gen).bfloat16()
        assert torch.equal(panel(x).view(torch.int16), released(x).view(torch.int16)), (
            rows
        )


def test_registry_follows_the_owner():
    gen = torch.Generator("cuda").manual_seed(1)
    _, codes, scales = _case((3072, 768), 6, gen)
    weight = torch.zeros((3072, 768), device="cuda", dtype=torch.bfloat16)
    assert panels.lookup(weight, 4) is None
    panel = panels.register(weight, codes, scales, 6)
    assert panels.lookup(weight, 4) is panel
    assert panels.lookup(weight, panels.MAX_ROWS + 1) is None
    del weight
    assert not any(entry[1] is panel for entry in panels._PANELS.values())
