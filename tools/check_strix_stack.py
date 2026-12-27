# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only gfx1151 cross-compilation and Strix draft and OP3 warm-up replay."""

import os
import site
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    os.environ.update(
        VLLM_TARGET_DEVICE="cpu",
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
        FLYDSL_GPU_ARCH="gfx1151",
        COMPILE_ONLY="1",
        TRITON_INTERPRET="0",
    )
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    import torch
    from triton.backends.compiler import GPUTarget
    from triton.compiler import CompiledKernel
    from triton.runtime.driver import driver

    import vllm

    assert torch.version.cuda is None and torch.version.hip is None
    vllm.__path__.append(str(Path(site.getsitepackages()[0]) / "vllm"))
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.models.mistral.mistral_large5.amd import (
        mlp,
    )
    from vllm.models.mistral.mistral_large5.amd import (
        rdna_draft_exact as draft,
    )
    from vllm.models.mistral.mistral_large5.amd import (
        sparse_mqa as mqa,
    )
    from vllm.models.mistral.mistral_large5.amd import (
        sparse_mqa_decode_gfx1151 as twin,
    )
    from vllm.v1.worker.gpu.warmup import _strix_drain_steps

    assert Path(draft.__file__).is_relative_to(root)
    driver.set_active(
        NS(
            get_current_target=lambda: GPUTarget("hip", "gfx1151", 32),
            get_current_device=lambda: 0,
            get_current_stream=lambda device: 0,
        )
    )

    def attention(enabled):
        with (
            patch.dict(
                os.environ, VLLM_MISTRAL_GFX1151_MQA_DECODE_TWIN=str(int(enabled))
            ),
            patch.dict(
                sys.modules, {"vllm.platforms.rocm": NS(on_gfx950=lambda: False)}
            ),
            patch.object(mqa, "verify_device"),
            patch.object(mqa, "GFX1151", True),
            patch.object(
                mqa,
                "get_current_vllm_config",
                return_value=NS(model_config=NS(hf_text_config=NS())),
            ),
        ):
            return mqa.SparseMQAImpl(16, 256, 256**-0.5, 1, kv_cache_dtype="fp8_ds_mla")

    off = attention(False)
    assert off.decode_kernel is off.kernel
    on = attention(True)
    assert on.decode_kernel is not on.kernel and on.kernel is off.kernel

    bf = torch.bfloat16
    kv = torch.empty((4096, 1, twin.FP8_ROW_BYTES), dtype=torch.uint8)

    def decode(m):
        q = torch.empty((m, 16, 256), dtype=bf)
        idx = torch.zeros((m, 1, 2048), dtype=torch.int32)
        counts = torch.full((m,), 2048, dtype=torch.int32)
        out = torch.empty_like(q)
        y, _, _ = on.decode_kernel(q, kv, idx, on.scale, topk_length=counts, out=out)
        assert y is out

    # Use real registration on small shells, without loading checkpoint weights.
    layer = mlp.ClampedReLU2FeedForward.__new__(mlp.ClampedReLU2FeedForward)
    torch.nn.Module.__init__(layer)
    with patch.object(RMSNorm, "dispatch_forward", return_value=None):
        norms = [RMSNorm(n, dtype=t) for n in (768, 3072) for t in (bf, torch.float32)]
    draft.install(torch.nn.ModuleList([*norms, layer]))
    assert layer.draft_exact
    kernels = [
        draft._rms_exact_kernel,
        draft._relu2_exact_kernel,
        twin._sparse_mqa_pipelined,
        twin._merge_splits,
    ]
    with ExitStack() as ctx:
        ctx.enter_context(patch.object(torch.Tensor, "is_cuda", True))
        ctx.enter_context(patch.object(twin, "num_compute_units", return_value=40))
        ctx.enter_context(
            patch.object(CompiledKernel, "launch_metadata", return_value=None)
        )
        launches = ctx.enter_context(patch.object(CompiledKernel, "run"))
        spies = [
            ctx.enter_context(patch.object(k, "_do_compile", wraps=k._do_compile))
            for k in kernels
        ]
        for depth in (1, 3):
            for k in kernels:
                k.device_caches.clear()
            for spy in spies:
                spy.reset_mock()
            draft.warmup(torch.device("cpu"))
            sizes = {
                len(ids) + depth * sum(flags)
                for ids, flags in _strix_drain_steps(depth)
            }
            assert set(range(1, 5)) <= sizes
            for m in sorted(sizes):
                if m <= 4:
                    decode(m)
            before = [s.call_count for s in spies]
            assert all(before)
            launches.reset_mock()
            for m in range(4, 0, -1):
                decode(m)
                for norm in norms:
                    x = torch.zeros((m, norm.weight.numel()), dtype=bf)
                    assert norm(x).shape == x.shape
                    y, r = norm.exact_add(x, x, norm.weight.data, norm.variance_epsilon)
                    assert y.shape == r.shape == x.shape
            for m in range(1, 17):
                draft.clamped_relu2_exact(torch.empty((m, 4096), dtype=bf), 16.0)
            assert launches.call_count == 4 * (2 + 2 * len(norms)) + 16
            assert before == [s.call_count for s in spies]
            print(
                "PASS MTP",
                depth,
                "warm specializations",
                before,
                "replay launches",
                launches.call_count,
                "zero additional JIT",
            )
        assert not draft.supported(torch.zeros((5, 3072), dtype=bf), norms[-1].weight)
        assert (
            twin.gfx1151_sparse_mqa_decode(
                torch.empty((5, 16, 256), dtype=bf),
                kv,
                torch.zeros(5, 1, 2048, dtype=torch.int32),
                on.scale,
                fp8=True,
            )
            is None
        )


if __name__ == "__main__":
    main()
