# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare per-rank startup calls with every pinned AITER prefill dispatch on CPU."""

import argparse
import csv
import ctypes
import hashlib
import os
import site
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
TABLES = "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE"
PAD_HASH = "269e2ba5748312a99a00e7303bd1a8c2d00f4140ef1ee3a1e9ccb68f98d2de67"
# Per-rank QKV, replicated index Q, O/shared down, shared up, dense up/down,
# and MTP input. Include a fallback even when the row bypasses it with K2.
SHAPES = {
    1: [
        (4608, 3072),
        (512, 3072),
        (3072, 4096),
        (4096, 3072),
        (12288, 3072),
        (3072, 12288),
        (3072, 6144),
    ],
    2: [
        (2560, 3072),
        (512, 3072),
        (3072, 2048),
        (2048, 3072),
        (6144, 3072),
        (3072, 6144),
        (3072, 3072),
    ],
}


def dispatch(image, recipe):
    lib = image / "jit/module_gemm_common.so"
    assert hashlib.sha256(lib.read_bytes()).hexdigest() == PAD_HASH
    pad = ctypes.CDLL(lib).getPaddedM
    pad.argtypes = [ctypes.c_int] * 4
    pad.restype = ctypes.c_int
    table = {}
    for path in recipe["env"][TABLES].split(":"):
        if path.startswith("@SRC@/"):
            file = ROOT / path.removeprefix("@SRC@/")
        else:
            file = image / path.split("/aiter/")[1]
        print(hashlib.sha256(file.read_bytes()).hexdigest(), file.name)
        with file.open() as f:
            for r in csv.DictReader(f):
                if (r["gfx"], r["cu_num"], r["w_scale_block"]) != (
                    "gfx950",
                    "256",
                    "1x32",
                ):
                    continue
                key = tuple(int(r[i]) for i in "MNK")
                if key not in table or float(r["us"]) < float(table[key]["us"]):
                    table[key] = r

    def keys(m, n, k):
        # gemm_op_common.find_padded_m_row, then the gfx950 BF16 launchers.
        for i in (m, pad(m, n, k, 0), pad(m, n, k, 1)):
            if (r := table.get((i, n, k))) is not None:
                break
        else:
            raise AssertionError(f"Uncovered heuristic {(m, n, k)}")
        assert r["libtype"] == "flydsl"
        name = r["kernelName"]
        assert max(m * n * 2, m * k, n * k) < 2**31 - 1
        if name.startswith("flydsl_mxfp8_4w_"):
            assert n % 256 == k % 256 == 0 and k >= 512
            parents = ((m + 255) // 256) * (n // 256)
            tail = parents % 256
            yield name, "256x256"
            if parents > 256 and 0 < tail <= 128:
                yield name, "128x128" if tail <= 64 else "128x256"
            # Activation shuffle. Weight shuffle arguments depend only on N,K.
            groups = (m + 31) // 32
            assert groups > 1
            yield (
                "_shuffle_scale_rm_kernel",
                f"rows16={m % 16 == 0}/groups16={groups % 16 == 0}",
            )
        elif name.startswith("flydsl_mxpsh_"):
            assert "_sk1" in name
            multi = name.startswith("flydsl_mxpsh_16x") and m > 1
            yield name, f"slrr/multi_row={multi}"
        else:
            assert name.startswith(("flydsl_bmm_mxfp8_", "flydsl_mxfp8_8w_"))
            assert "_ns" not in name
            yield name, "1x32"

    return keys


def trace(tp, rank, depth, enabled):
    import torch

    from vllm.v1.worker.gpu import warmup as w

    calls = []

    def record(x, weight, xs, ws, dtype):
        m, k = x.shape
        n = weight.shape[0]
        assert x.dtype == weight.dtype == torch.float8_e4m3fn
        assert xs.dtype == ws.dtype == torch.float8_e8m0fnu
        assert dtype == torch.bfloat16 and weight.shape == (n, k)
        assert xs.shape == (m, k // 32) and ws.shape == (n, k // 32)
        assert all(z.is_contiguous() and z.is_meta for z in (x, weight, xs, ws))
        calls.append((m, n, k))

    cfg = NS(
        kernel_config=NS(enable_jit_warmup=True),
        speculative_config=NS(method="mtp"),
        num_scheduled_spec_tokens=depth,
        parallel_config=NS(world_size_across_dp=tp, tensor_parallel_size=tp, rank=rank),
        cache_config=NS(cache_dtype="bfloat16"),
    )
    runner = NS(
        vllm_config=cfg,
        model_config=NS(quantization="mistral_large5"),
        device=torch.device("meta"),
        max_num_reqs=64,
        decode_query_len=depth + 1,
    )
    with (
        patch.object(w.current_platform, "is_rocm", return_value=True),
        patch.object(w.current_platform, "is_device_capability", return_value=True),
        patch.object(w.envs, f"VLLM_ROCM_ML5_TP{tp}_PREFILL_WARMUP", enabled),
        patch.object(w, "_warmup_bf16_sparse_mqa"),
        patch.object(w, "run_context_prefill_warmup", return_value=True),
        patch.object(w, "run_mixed_prefill_decode_warmup", return_value=True),
        patch.dict(sys.modules, aiter=NS(gemm_a8w8_blockscale_bpreshuffle=record)),
    ):
        w._warmup_mistral_mtp(runner, None, None)
    return calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "aiter", type=Path, help="Extracted pinned image aiter directory"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    import torch

    import vllm

    assert torch.version.hip is torch.version.cuda is None
    vllm.__path__.append(str(Path(site.getsitepackages()[0]) / "vllm"))
    from vllm import envs

    recipe = yaml.safe_load((ROOT / "profiles/rc/mi-released-rc3b.yaml").read_bytes())
    keys = dispatch(args.aiter.resolve(), recipe)
    with args.output.open("w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "tp",
                "rank",
                "N",
                "K",
                "kernel",
                "specialization",
                "first",
                "last",
                "warm_M",
            ]
        )
        for tp, shapes in SHAPES.items():
            flag = f"VLLM_ROCM_ML5_TP{tp}_PREFILL_WARMUP"
            assert flag not in os.environ and not getattr(envs, flag)
            expected = defaultdict(list)
            for n, k in shapes:
                for m in range(1, 16385):
                    for name, variant in keys(m, n, k):
                        runs = expected[n, k, name, variant]
                        if runs and runs[-1][1] + 1 == m:
                            runs[-1][1] = m
                        else:
                            runs.append([m, m])
            if tp == 2:
                target = "flydsl_mxpsh_64x128x256_F8_F8_B16_w4_x4_sk1"
                assert [609, 640] in expected[
                    6144, 3072, target, "slrr/multi_row=False"
                ]
            for rank in range(tp):
                assert trace(tp, rank, 3, False) == []
                for row, profile in recipe["rows"].items():
                    if profile["tp"] != tp:
                        continue
                    assert (recipe["env"] | profile["env"])[flag] == "1"
                    calls = trace(tp, rank, profile["mtp"], True)
                    actual = defaultdict(list)
                    for m, n, k in calls:
                        for name, variant in keys(m, n, k):
                            actual[n, k, name, variant].append(m)
                    assert actual.keys() == expected.keys(), (
                        actual.keys() ^ expected.keys()
                    )
                    print(
                        row, rank, "calls", len(calls), "keys", len(actual), "missing 0"
                    )
                for key, ranges in expected.items():
                    for first, last in ranges:
                        out.writerow(
                            [
                                tp,
                                rank,
                                *key,
                                first,
                                last,
                                " ".join(map(str, actual[key])),
                            ]
                        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
