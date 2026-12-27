# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay scheduler prompts through gfx1151 dispatch without starting a server.

FlyDSL factory arguments are recorded at the launch boundary. Set
STRIX_OFFLINE_FLYDSL=1 to compile every unique key on CPU. The Triton
route and prefill metadata kernels are cross-compiled without a device launch.
"""

import json
import os
import site
import sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

from check_strix_evidence import scheduler


def check_chunk_metadata(widths):
    """Cross-compile on the c16 MTP1 path, then replay real chunk launches."""
    import torch

    from vllm.v1.attention.backends.mla import indexer

    owner = indexer._BUILD_PREFILL_CHUNK_METADATA_KERNEL
    kernel = owner.kernel
    kernel.device_caches.clear()
    with patch.object(kernel, "_do_compile", wraps=kernel._do_compile) as compile_op:
        assert scheduler(1, True, True, compile_metadata=True) == widths
        warm = compile_op.call_count
        # Three scalar classes per bound and independent alignment of
        # uncompressed and cumulative lengths. TP1 always aligns the latter.
        assert warm == 3 * 3 * 2 * 2 and owner.BLOCK_SIZE == 1024
        for call in compile_op.call_args_list:
            print("KEYS BuildPrefillChunkMetadataKernel", call.args[0])
        for batch in (8, 16):
            # Every leading decode count, including all four int32 offsets.
            # Exercise exact-one, divisible-by-16 and ordinary slice bounds.
            for first in range(batch):
                for n in (1, 15, 16, 1023, 1024, 1025, 8192):
                    lens = torch.ones(batch, dtype=torch.int32)
                    lens[first] = n
                    loc = torch.zeros(batch + 1, dtype=torch.int32)
                    torch.cumsum(lens, dim=0, out=loc[1:])
                    for start in (0, 1, 2, 16):
                        if start >= n:
                            continue
                        indexer.build_prefill_chunk_metadata(
                            first,
                            batch,
                            loc,
                            loc,
                            lens,
                            lens,
                            lens,
                            torch.empty(batch, 1, dtype=torch.int32),
                            compress_ratio=1,
                            query_slice=slice(start, n),
                        )
            assert compile_op.call_count == warm, (batch, warm, compile_op.call_count)
            print(
                f"PASS c{batch} BuildPrefillChunkMetadataKernel BLOCK_SIZE=1024 "
                f"{warm} warm keys, zero new JIT"
            )


def main():
    if not __debug__:
        raise RuntimeError("Requires assertions")
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    os.environ.update(
        VLLM_TARGET_DEVICE="cpu",
        HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
        CUDA_VISIBLE_DEVICES="",
        COMPILE_ONLY="1",
        FLYDSL_GPU_ARCH="gfx1151",
        TRITON_INTERPRET="0",
    )
    import torch
    from triton.backends.compiler import GPUTarget
    from triton.compiler import CompiledKernel
    from triton.runtime.driver import driver

    import vllm

    assert torch.version.hip is torch.version.cuda is None
    vllm.__path__.append(str(Path(site.getsitepackages()[0]) / "vllm"))
    from vllm.model_executor.kernels.linear.mxfp8 import rdna
    from vllm.models.mistral.mistral_large5.amd import rdna_gdp, sparse_mqa
    from vllm.models.mistral.mistral_large5.amd import rdna_mxfp4 as experts

    widths = scheduler(3, True, True)
    assert scheduler(0, True, False) == widths
    driver.set_active(
        NS(
            get_current_target=lambda: GPUTarget("hip", "gfx1151", 32),
            get_current_device=lambda: 0,
            get_current_stream=lambda device: 0,
        )
    )
    rocm = NS(on_gfx1151=lambda: True, on_gfx1201=lambda: False)
    with ExitStack() as stack:

        def replace(obj, attr, value):
            stack.enter_context(patch.object(obj, attr, value))

        stack.enter_context(patch.dict(sys.modules, {"vllm.platforms.rocm": rocm}))
        from vllm.model_executor.kernels.linear.mxfp4 import rdna_mx4_exact as g4
        from vllm.model_executor.kernels.linear.mxfp4 import rdna_mx4_wide as wide
        from vllm.model_executor.kernels.linear.mxfp8 import rdna_bf16_prefill as bf
        from vllm.model_executor.kernels.linear.mxfp8 import rdna_flydsl as native
        from vllm.model_executor.kernels.linear.mxfp8 import rdna_mx4_dense as mx
        from vllm.model_executor.kernels.linear.mxfp8 import rdna_mx8_exact as g8
        from vllm.models.mistral.mistral_large5.amd import rdna_mxfp4_flydsl as gemv
        from vllm.models.mistral.mistral_large5.amd import (
            rdna_mxfp4_flydsl_gfx1151 as batch,
        )
        from vllm.models.mistral.mistral_large5.amd import rdna_mxfp4_zskip_gfx1151 as z

        replace(torch.cuda, "current_stream", lambda *args: None)
        replace(torch.Tensor, "is_cuda", True)
        replace(CompiledKernel, "launch_metadata", lambda *args: None)
        replace(CompiledKernel, "run", MagicMock())
        check_chunk_metadata(widths)
        replace(rdna, "_ON_GFX1151", True)
        replace(rdna_gdp, "GFX1151", True)
        replace(gemv, "GFX1151", True)
        replace(rdna, "_flydsl_gemv", lambda: native.flydsl_gemv)
        replace(rdna, "_skinny_gemm", MagicMock())
        replace(mx, "relu2_table", lambda *args: None)
        replace(mx, "_build_splitk_reduce", MagicMock())
        replace(experts, "_flydsl_decode", lambda: gemv.flydsl_decode_matmul)
        replace(experts, "reduce_experts", lambda *args: None)
        # Keep the real single-request metadata predicate and grouping logic.
        md = object.__new__(sparse_mqa.SparseMQAMetadata)
        md.query_start_loc = torch.tensor([0, 1], dtype=torch.int32)
        replace(batch, "is_forward_context_available", lambda: True)
        replace(batch, "get_forward_context", lambda: NS(attn_metadata={"layer": md}))
        keys = defaultdict(set)

        compiled = set()
        offline = os.environ.get("STRIX_OFFLINE_FLYDSL") == "1"

        def capture(label, build):
            def factory(*args, **kwargs):
                def launch(*params):
                    key = args + tuple(sorted(kwargs.items()))
                    keys[label].add(key)
                    if offline and (label, key) not in compiled:
                        from flydsl import compiler
                        from flydsl.utils import env

                        assert env.compile.compile_only and params[-1] is None
                        # Flattened CPU placeholders have the same type and size.
                        # Only the resulting gfx1151 object is needed.
                        inputs = [
                            torch.empty_like(v, device="cpu")
                            if isinstance(v, torch.Tensor)
                            else v
                            for v in params
                        ]
                        launcher = build(*args, **kwargs)
                        assert compiler.compile(launcher.args[0], *inputs) is None
                        compiled.add((label, key))
                        print("OFFLINE", label, key)

                return launch

            return factory

        for module, fn, label in [
            (g4, "_build_gemv_1151_fused", "mx4_gemv_1151_fused"),
            (g4, "_build_wmma_1151", "mx4_wmma_1151"),
            (g8, "_build_gemv_1151", "mx8_gemv_1151"),
            (g8, "_build_wmma_1151", "mx8_wmma_1151"),
            (mx, "_build_gemv", "rdna_mx4_gemv"),
            (mx, "_build_wmma", "mx4_wmma_kernel"),
            (mx, "_build_rot32", "mx4_rot32"),
            (native, "_build_mxfp8", "rdna_mxfp8_gemv"),
            (bf, "_build_dense_bf16_gemm", "dense_bf16_gemm_gfx11"),
            (gemv, "_build", "rdna_mxfp4_gemv"),
            (z, "_build_zskip_w2_fma", "zskip_w2_fma_kernel"),
        ]:
            assert Path(module.__file__).is_relative_to(root)
            replace(module, fn, capture(label, getattr(module, fn)))

        def meta(*shape, dtype=torch.bfloat16):
            return torch.empty(shape, dtype=dtype, device="meta")

        def u8(*shape):
            return meta(*shape, dtype=torch.uint8)

        shared = [(4096, 3072), (3072, 4096), (4608, 3072), (512, 3072)]
        dense = [(12288, 3072), (3072, 12288)]
        gdp = (18432, 3072)

        def projections(m, mixed):
            x = meta(m, 3072)
            if mixed:
                w, s = u8(18432, 1536), u8(18432, 96)
                if m <= 5:
                    assert (
                        g4.rdna_mx4_gdp_fused_1151(x, w, s, meta(96, 3072)) is not None
                    )
                else:
                    assert g4.rdna_mx4_linear(x, w, s) is not None
                for n, k in dense:
                    assert (
                        mx.rdna_mx4_dense_linear(
                            meta(m, k), u8(n, k // 2), u8(n, k // 32), relu2=n == 12288
                        )
                        is not None
                    )
            else:
                rdna_gdp._project(
                    x,
                    meta(*gdp, dtype=torch.float8_e4m3fn),
                    u8(18432, 96),
                    wide_gdp=True,
                )
            for n, k in shared + ([] if mixed else dense):
                # At 8+ rows panels/WMMA or skinny Triton supersede full-row
                # FlyDSL GEMV, except for the narrow indexer.
                if m <= 7 or (n == 512 and m <= 16):
                    rdna._rdna_mxfp8_linear(meta(m, k), u8(n, k), u8(n, k // 32), None)

        def wide_prefill(m, mixed):
            # Conservative envelope of tuned weight layouts. A real model
            # selects one stride per layer. Probe both sides of the tile tail.
            for n, k in bf._TILES:
                if (n, k) == gdp and mixed:
                    continue
                for stride in (k, k + 64):
                    w = meta(n, stride)[:, :k]
                    bf.flydsl_dense_bf16_gemm(meta(m, k), w, relu2=mixed and n == 12288)
            if mixed:
                wide.panel_gemm(meta(m, 3072), meta(*gdp))
            else:
                rdna_gdp._project(
                    meta(m, 3072),
                    meta(*gdp, dtype=torch.float8_e4m3fn),
                    u8(18432, 96),
                    meta(*gdp),
                    wide_gdp=True,
                )

        for tier in ("mixed", "late16"):
            mixed = tier == "mixed"
            keys.clear()
            for m in widths:
                if m <= 48:
                    projections(m, mixed)
                elif m >= 2048:
                    wide_prefill(m, mixed)

            def rows(name):
                return {a[0] for a in keys[name]}

            assert rows("mx4_wmma_1151" if mixed else "mx8_wmma_1151") == set(
                range(6, 49)
            )
            assert rows("rdna_mxfp8_gemv") == set(range(1, 17))
            if mixed:
                for label, lo, hi in [
                    ("rdna_mx4_gemv", 1, 7),
                    ("mx4_rot32", 8, 16),
                    ("mx4_wmma_kernel", 8, 48),
                ]:
                    assert rows(label) == set(range(lo, hi + 1))
            tails = defaultdict(set)
            for n, k, stride, tail, *opts in keys["dense_bf16_gemm_gfx11"]:
                tails[(n, k, stride, *opts)].add(tail)
            assert tails and all(t == {True, False} for t in tails.values())
            before = {k: set(v) for k, v in keys.items()}
            for m in range(48, 0, -1):
                projections(m, mixed)
            for m in (2048, 2092, 2654, 3006, 4095, 4096, 4107, 8189, 8191, 8192):
                wide_prefill(m, mixed)
            assert before == keys
            for label, args in sorted(keys.items()):
                print("KEYS", tier, label, json.dumps(sorted(args, key=repr)))
            print(
                "PASS",
                tier,
                "M1-48 and wide prefill replay without missing factory keys",
            )
        keys.clear()
        route = experts._group_routes
        route.device_caches.clear()
        compile_op = stack.enter_context(
            patch.object(route, "_do_compile", wraps=route._do_compile)
        )

        def routed(m):
            md.query_start_loc[1] = m
            z.rdna_mxfp4_experts_zskip_gfx1151(
                torch.empty(m, 768, dtype=torch.bfloat16),
                u8(512, 4096, 384),
                u8(512, 4096, 24),
                u8(512, 768, 2048),
                u8(512, 768, 128),
                torch.zeros(m, 10, dtype=torch.int32),
                torch.ones(m, 10),
                16.0,
            )

        for m in widths:
            if 5 <= m <= 48:
                before = compile_op.call_count
                routed(m)
                if before != compile_op.call_count:
                    keys["_group_routes"].add(
                        (1 << (10 * m - 1).bit_length(), 10 * m % 16 == 0)
                    )
        assert keys["_group_routes"] == {
            (b, a)
            for b in (64, 128, 256, 512)
            for a in (False, True)
            if b > 64 or not a
        }
        assert keys["rdna_mxfp4_gemv"] == {(4096, 768, 10, False, True, 4, False)}
        assert keys["zskip_w2_fma_kernel"] == {(z._ROUTE_GROUPS, 8, 0, 6, True)}
        for m in range(48, 4, -1):
            routed(m)
        assert compile_op.call_count == 7
        for label, args in keys.items():
            print("KEYS both", label, json.dumps(sorted(args, key=repr)))
        print("PASS grouped W1, zskip W2 and Triton route replay with zero new JIT")


if __name__ == "__main__":
    main()
