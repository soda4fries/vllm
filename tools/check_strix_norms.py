# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only gfx1151 cross-compilation and certified-head drain regression."""

import hashlib
import os
import site
import sys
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
    from vllm.models.mistral.mistral_large5.amd import certified_head_strix as ch

    assert Path(ch.__file__).is_relative_to(root)
    # Use the real AMD compiler, specialization keys and JIT cache. Intercept
    # only the device lookup and final launch, before loading any GPU binary.
    driver.set_active(
        NS(
            get_current_target=lambda: GPUTarget("hip", "gfx1151", 32),
            get_current_device=lambda: 0,
            get_current_stream=lambda device: 0,
        )
    )
    rocm = NS(on_gfx1151=lambda: True, on_gfx1201=lambda: False)
    kernel = ch._norms
    w = torch.ones((8, 3072), dtype=torch.bfloat16)
    misses = []
    for mx8 in (False, True):
        kernel.device_caches.clear()
        with (
            patch.dict(sys.modules, {"vllm.platforms.rocm": rocm}),
            patch.object(torch.Tensor, "is_cuda", True),
            patch.object(torch.accelerator, "empty_cache"),
            patch.object(kernel, "_do_compile", wraps=kernel._do_compile) as compile_op,
            patch.object(CompiledKernel, "launch_metadata", return_value=None),
            patch.object(CompiledKernel, "run") as launch,
        ):
            if mx8:
                q = w.to(torch.float8_e4m3fn)
                scales = torch.full((8, 96), 127, dtype=torch.uint8)
                head = ch.StrixCertifiedMX8Head(q, scales)
            else:
                head = ch.StrixCertifiedHead(w, None)
            assert head.ready and head.valid.item() == 1
            launch.assert_not_called()
            print(
                "MX8" if mx8 else "BF16",
                "registration specializations",
                compile_op.call_count,
            )
            for m in (4, 3, 2, 1):
                x = w[:m].clone()
                seed = torch.eye(m, dtype=torch.float32)
                ids = seed.argmax(-1).int()
                for mask in (None, torch.full((m, 8192), -1, dtype=torch.int32)):
                    before = compile_op.call_count
                    binary = kernel[(m,)](
                        x,
                        seed,
                        torch.empty(m),
                        torch.empty(m),
                        head.valid,
                        ids,
                        mask,
                        M=m,
                        K=3072,
                    )
                    if compile_op.call_count != before:
                        misses.append((mx8, m, mask is not None))
                    print(
                        "hsaco",
                        mx8,
                        m,
                        mask is not None,
                        hashlib.sha256(binary.asm["hsaco"]).hexdigest(),
                    )
            assert launch.call_count == 8 and compile_op.call_count == 8
    assert not misses, f"JIT at inference (MX8, M, masked): {misses}"
    print("PASS both heads, M1-4, with and without grammar, zero inference JIT")


if __name__ == "__main__":
    main()
