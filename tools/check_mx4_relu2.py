# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU dispatch and warmup checks for the Strix Mixed W1 activation."""

import os
import site
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    for key in list(os.environ):
        if key.startswith("VLLM_"):
            del os.environ[key]
    os.environ.update(
        VLLM_TARGET_DEVICE="cpu",
        FLYDSL_GPU_ARCH="gfx1151",
        COMPILE_ONLY="1",
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
    )
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    import torch

    import vllm

    assert torch.version.cuda is None and torch.version.hip is None
    vllm.__path__.append(str(Path(site.getsitepackages()[0]) / "vllm"))
    from vllm import envs
    from vllm.model_executor.kernels.linear.mxfp8 import rdna
    from vllm.models.mistral.mistral_large5.amd import dense_mixed as mx
    from vllm.models.mistral.mistral_large5.amd import mlp

    rocm = NS(on_gfx1151=lambda: True, on_gfx1201=lambda: False)
    with patch.dict(sys.modules, {"vllm.platforms.rocm": rocm}):
        from vllm.model_executor.kernels.linear.mxfp8 import (
            rdna_bf16_prefill as bf,
        )
        from vllm.model_executor.kernels.linear.mxfp8 import (
            rdna_mx4_dense as dense,
        )

        # Keep the FlyDSL modules installed for the dynamic imports in dense_wide.
        for mod in (bf, dense):
            assert Path(mod.__file__).is_relative_to(root)
        envs.disable_envs_cache()
        assert not envs.VLLM_ROCM_ML5_MX4_FUSED_RELU2
        bits = torch.arange(65536, dtype=torch.int32).short().view(torch.bfloat16)
        ref = mlp.clamped_relu2(bits, 16.0)
        assert torch.equal(
            dense.apply_relu2(bits, 16.0).view(torch.int16), ref.view(torch.int16)
        )
        for enabled in (False, True):
            os.environ["VLLM_ROCM_ML5_MX4_FUSED_RELU2"] = str(int(enabled))
            check_dispatch(torch, mx, mlp, bf, dense, rdna, enabled)
        print("PASS W1 off bytes, decode, Triton, FlyDSL, W2 and warmup")


def check_dispatch(torch, mx, mlp, bf, dense, rdna, enabled):
    def expand(w, s):
        return w.new_empty((w.size(0), 2 * w.size(1)), dtype=torch.bfloat16)

    def small(x, w, s, clamp):
        return dense.rdna_mx4_dense_linear(x, w, s, relu2=bool(clamp), clamp=clamp)

    triton = MagicMock()
    with (
        patch.object(torch.cuda, "current_stream"),
        patch.object(torch.Tensor, "is_cuda", True),
        patch.object(torch.accelerator, "synchronize"),
        patch.object(torch.ops.vllm, "rdna_mx4_w4a16", small),
        patch.object(dense, "expand_mx4", expand),
        patch.object(dense, "_relu2_bf16", triton),
        patch.object(dense, "_build_wmma"),
        patch.object(dense, "_select_config", return_value=(1,)),
        patch.object(dense, "relu2_table"),
        patch.object(bf, "_build_dense_bf16_gemm") as fly,
        patch.object(rdna, "rdna_bf16_prefill", torch.nn.functional.linear),
        patch.object(mlp, "clamped_relu2", side_effect=lambda y, c: y) as old,
    ):
        for n, k, clamp in ((12288, 3072, 16.0), (3072, 12288, 0.0)):
            w = torch.empty((n, k // 2), dtype=torch.uint8, device="meta")
            s = w.new_empty((n, k // 32))
            for rows in (48, 49, 2047, 2048, 4095, 4096, 4097, 8192):
                x = w.new_empty((rows, k), dtype=torch.bfloat16)
                y = mx._dense_wide(x, w, s, clamp)
                assert y.shape == (rows, n)
                assert fly.call_count == int(enabled and clamp and rows >= 4096)
                if fly.called:
                    assert fly.call_args.kwargs["RELU2"]
                assert triton.__getitem__.return_value.call_count == int(
                    enabled and clamp and 48 < rows < 4096
                )
                assert old.call_count == int(not enabled and clamp and rows > 48)
                for mock in (triton, fly, old):
                    mock.reset_mock()
            method = object.__new__(mx.PackedMx4Dense)
            layer = NS(quant_method=method, weight=w)
            with patch.object(method, "apply_weights") as warm:
                mx._warm_wide([layer, layer])
                fused = enabled and bool(clamp)
                expected = [2048, 2049, 4096, 4097] if fused else [2048, 2049]
                assert [c.args[1].size(0) for c in warm.call_args_list] == expected
                assert all(
                    c.kwargs["relu2_clamp"] == (16.0 if fused else 0.0)
                    for c in warm.call_args_list
                )


if __name__ == "__main__":
    main()
