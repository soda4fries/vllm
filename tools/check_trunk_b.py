# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only TP1 patch B dispatch tests, with device launches replaced."""

import os
import site
import sys
from importlib import reload
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from check_trunk_overlap import ROOT, load_profile


def check_act():
    import torch

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.kernels.linear.mxfp8.aiter import (
        AiterFlyDSLMxfp8LinearKernel,
    )
    from vllm.models.mistral.mistral_large5.amd import mlp, rdna_decode

    with (
        patch.object(rdna_decode, "GFX950", True),
        patch.dict(os.environ, NC48_OP2_MX8_UP="flydsl", NC48_ML5_MX8_UP="triton"),
    ):
        reload(mlp)
        assert mlp._W1_ACT
        act = mlp.gfx950_mx8_act
        key = mlp.kMxfp8Dynamic

        def activation(m, n):
            q = torch.empty(m, n, dtype=torch.float8_e4m3fn)
            s = torch.empty(m, n // 32, dtype=torch.uint8)
            return mlp.QuantizedActivation(q, s, torch.bfloat16, q.shape, key)

        for n in (4096, 12288):
            layer = mlp.ClampedReLU2FeedForward.__new__(mlp.ClampedReLU2FeedForward)
            torch.nn.Module.__init__(layer)
            layer.clamp_scale = 16.0
            layer.w1 = NS(
                weight=torch.empty(n, 3072, dtype=torch.float8_e4m3fn),
                weight_scale=torch.empty(n, 96, dtype=torch.float8_e8m0fnu),
                quant_method=NS(kernel=object.__new__(AiterFlyDSLMxfp8LinearKernel)),
                bias=None,
            )
            layer.w2 = Mock(
                side_effect=lambda x: (x, None),
                _input_quant_key=key,
                requires_unquantized_input=False,
            )
            with (
                patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=False
                ),
                patch.object(act, "run", side_effect=act._project_fake) as fused,
                patch.object(
                    rocm_aiter_ops,
                    "gemm_a8w8_blockscale_bpreshuffle",
                    return_value=torch.empty(129, n, dtype=torch.bfloat16),
                ) as ref,
                patch.object(mlp, "_quantized_relu2", return_value=activation(129, n)),
            ):
                for m in range(1, 130):
                    y = layer(activation(m, 3072))
                    assert y.data.shape == (m, n) and y.scale.shape == (m, n // 32)
                    assert y.quant_key == key and y.orig_dtype == torch.bfloat16
                assert fused.call_count == 128 and layer.w2.call_count == 129
                ref.assert_called_once()
    print("PASS W1_ACT two widths M1-128, M129 fallback, OP2/A13 exclusion")


def check_gdp():
    import torch

    from vllm.models.mistral.mistral_large5.amd import (
        gdp,
        gfx950_window_conv,
    )
    from vllm.models.mistral.mistral_large5.amd import (
        gfx950_gdp_conv_window as win,
    )

    assert gdp._GDP_CONV and gdp._WINDOW_CONV == "flydsl"
    with (
        patch.multiple(gdp.rdna_decode, GFX950=True, MAX_DECODE_TOKENS=160),
        patch.object(win, "run") as launch,
        patch.object(
            gfx950_window_conv, "run", side_effect=lambda *a: a[-1]
        ) as conv_run,
        patch.object(gfx950_window_conv, "_report"),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        patch.object(torch.Tensor, "is_cuda", True),
    ):
        for steps in (2, 4):
            d = 24 * 704
            conv = torch.empty(8, steps + 2, d, dtype=torch.bfloat16).transpose(1, 2)
            taps = torch.empty(d, 4, dtype=torch.bfloat16)
            layer = NS(
                local_k_heads=24,
                local_v_heads=24,
                head_k_dim=128,
                head_v_dim=64,
                num_householder=3,
                decay_lower_bound=None,
                A_log=None,
                dt_bias=None,
                kv_cache=(conv, torch.empty(8, 24, 64, 128)),
                _conv_state_and_weight=lambda c=conv, t=taps: (c, t),
            )
            for m in (4, 32, 64, 128, 160, 161):
                x = torch.empty(m, d, dtype=torch.bfloat16)
                gates = x.new_empty(m, 96)
                slots = torch.zeros(m // steps, steps, dtype=torch.int32)
                starts = torch.arange(0, m + 1, steps, dtype=torch.int32)
                accepted = torch.ones(len(slots), dtype=torch.int32)
                out = x.new_empty(m, 24, 64)
                args = layer, x, gates, slots, starts
                assert not gdp._fused_window(*args, None, out)
                if m > 160:
                    assert not gdp._fused_window(*args, accepted, out)
                    continue
                assert gdp.MistralGDPAttention._decode(*args, accepted, out=out) is out
                launch.assert_called_once()
                conv_run.assert_not_called()
                launch.reset_mock()
                if (m, steps) not in ((32, 4), (64, 4), (128, 2)):
                    continue
                # A mixed batch has no preallocated output. Exercise the real
                # A13 shape guard and require exactly one recurrence per call.
                with (
                    patch.multiple(
                        gdp.rdna_decode, INVARIANT=True, USE_FUSED_DECODE=True
                    ),
                    patch.object(gdp.rdna_decode, "gdp_step") as step,
                ):
                    gdp.MistralGDPAttention._decode(*args, accepted)
                    step.assert_called_once()
                    conv_run.assert_called_once()
                    with patch.object(gdp, "_GDP_CONV", False):
                        gdp.MistralGDPAttention._decode(*args, accepted, out=out)
                    assert step.call_count == conv_run.call_count == 2
                    assert all(c.args[0] == "flydsl" for c in conv_run.call_args_list)
                    conv_run.reset_mock()
                    launch.assert_not_called()
    print("PASS fused GDP priority, mixed A13 fallback and standalone A13")


def check_bf16():
    import torch

    from vllm.models.mistral.mistral_large5.amd import flydsl_exact_bf16 as f

    assert f._WIDE_M128

    def matrix(m, k):
        return torch.empty(m, k, device="meta", dtype=torch.bfloat16)

    with (
        patch.object(f, "_valid", return_value=True),
        patch.object(f, "_project", return_value=True),
        patch.object(f, "compile_coop_wide_gemm") as wide,
        patch.object(f, "compile_exact_small_gemm") as small,
        patch.object(f.fx, "Stream"),
        patch.object(torch.cuda, "current_stream"),
        patch.object(f, "ptr_arg"),
    ):
        for enabled in (False, True):
            with patch.object(f, "_WIDE_M128", enabled):
                for m in range(65, 161):
                    ok = enabled and m in range(72, 129, 8)
                    x = matrix(m, 3072)
                    assert (
                        f.try_gdp(x, matrix(18432, 3072), matrix(96, 3072)) is not None
                    ) == ok
                    assert f.try_gdp(x, matrix(9216, 3072), matrix(48, 3072)) is None
                    assert (
                        f.try_linear(matrix(m, 768), matrix(3072, 768)) is not None
                    ) == ok
        assert wide.call_count == small.call_count == 8
    print("PASS BF16_M128 exact shape selection on/off for M65-160")


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    for key in list(os.environ):
        if key.startswith(("VLLM_", "NC48_")):
            del os.environ[key]
    os.environ.update(
        VLLM_TARGET_DEVICE="cpu",
        HIP_VISIBLE_DEVICES="",
        CUDA_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
        FLYDSL_GPU_ARCH="gfx950",
        COMPILE_ONLY="1",
    )
    load_profile("pf6/o128.env")
    load_profile("gfx950-tp1-patch-b.env")
    os.environ["VLLM_ROCM_ML5_WINDOW_CONV"] = "flydsl"
    sys.path.insert(0, str(ROOT))
    import torch

    import vllm

    assert torch.version.cuda is None and torch.version.hip is None
    vllm.__path__.append(str(site.getsitepackages()[0]) + "/vllm")
    from vllm import envs
    from vllm.models.mistral.mistral_large5.amd import gfx950_sum_norm as sn
    from vllm.models.mistral.mistral_large5.amd import gfx950_tp1_route_up as up

    envs.disable_envs_cache()
    factors = envs.compile_factors()
    for flag in ("W1_ACT", "SUM_NORM", "GDP_CONV_WINDOW", "BF16_M128"):
        key = "VLLM_ROCM_ML5_" + flag
        assert getattr(envs, key)
        with patch.dict(os.environ, {key: "0"}):
            assert factors[key] != envs.compile_factors()[key]
    key = "VLLM_ROCM_ML5_WINDOW_CONV"
    assert factors[key] == "flydsl"
    for backend in ("off", "triton"):
        with patch.dict(os.environ, {key: backend}):
            assert envs.compile_factors()[key] == backend
    print("PASS five independent compile cache keys")
    assert sn.ENABLED and envs.VLLM_ROCM_ML5_OP7_SUM_NORM == "off"
    with patch.dict(os.environ, VLLM_ROCM_ML5_OP7_SUM_NORM="fly"):
        reload(sn)
        with sn.pending("weight", 1e-5) as state:
            assert sn.take_pending() == ("weight", 1e-5)
            assert sn.take_pending() is None and state[0]
    with (
        patch.dict(os.environ, VLLM_ROCM_ML5_TP1_ROUTE_UP="1"),
        patch.object(up.rdna_decode, "GFX950", True),
    ):
        cfg = NS(
            parallel_config=NS(
                tensor_parallel_size=1,
                world_size_across_dp=1,
                prefill_context_parallel_size=1,
            )
        )
        for n in (1, 2, 3):
            cfg.speculative_config = NS(method="mtp", num_speculative_tokens=n)
            assert up._eligible(cfg) == (n == 3)
    print("PASS single SUM_NORM with both selectors and MTP3-only route-up")
    check_act()
    stubs = {
        f"aiter.ops.flydsl.kernels{suffix}": Mock()
        for suffix in ("", ".kernels_common", ".dpp_utils", ".tensor_shim")
    }
    with patch.dict(sys.modules, stubs):
        check_gdp()
        check_bf16()


if __name__ == "__main__":
    main()
