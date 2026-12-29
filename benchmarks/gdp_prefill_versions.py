# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DRAFT: compare the Mistral 5 GDP prefill versions on one MI355X.

    python benchmarks/gdp_prefill_versions.py

Times one layer from the projected Q/K/V to the outputs and final states
(convolution included, linear layers excluded), and compares every version's
output, recurrent state and convolution state with today's.
"""

import argparse
import statistics
import time

import torch

from vllm.models.mistral.mistral5.amd import gdp, gdp_chunk_joined
from vllm.platforms.rocm import on_gfx950
from vllm.third_party.flash_linear_attention.ops import (
    chunk_delta_h,
    chunk_o,
    chunk_scaled_dot_kkt,
    solve_tril,
    wy_fast,
)
from vllm.triton_utils import triton

H, K, V, U = 24, 128, 64, 3
DIM = H * (K + U * K + U * V)


def tuner(kernel):
    while not hasattr(kernel, "configs"):
        kernel = kernel.fn
    return kernel


class Case:
    def __init__(self, seqs: int, tokens: int) -> None:
        torch.manual_seed(0)
        total = seqs * tokens
        opts = dict(device="cuda", dtype=torch.bfloat16)
        self.x = torch.randn(total, DIM + H * V, **opts)[:, :DIM]
        self.weight = torch.randn(DIM, 4, **opts) * 0.5
        self.conv = torch.randn(seqs, DIM, 3, **opts)
        self.ssm = 0.05 * torch.randn(seqs, H, V, K, device="cuda")
        self.g = -0.4 * torch.rand(total, H, device="cuda")
        self.beta = torch.rand(total, H, U, device="cuda")
        self.lens = [tokens] * seqs
        self.starts = torch.arange(seqs + 1, device="cuda", dtype=torch.int32) * tokens
        self.slots = torch.arange(seqs, device="cuda", dtype=torch.int32)
        self.has = torch.ones(seqs, device="cuda", dtype=torch.bool)

    def run(self, version: str, conv: torch.Tensor):
        gdp.set_prefill_version(version)
        if version in ("tan_full", "joined"):
            q, k, v = gdp.gdp_conv_prep(
                self.x,
                self.weight,
                conv,
                self.slots,
                self.has,
                self.starts,
                num_k_heads=H,
                num_v_heads=H,
                updates=U,
                k_dim=K,
                v_dim=V,
            )
            out = self.x.new_empty(self.x.size(0), H, V)
            state = gdp.gated_delta_net_prefill_compact(
                q,
                k,
                v,
                self.g,
                self.beta,
                self.ssm,
                self.starts,
                U,
                out,
                query_lens_cpu=self.lens,
                joined=version == "joined",
            )
            return out, state
        mixed = gdp.causal_conv1d_fn(
            self.x.T, self.weight, None, conv, self.starts, self.slots, self.has
        ).T
        q, k, v = mixed.split([H * K, H * U * K, H * U * V], -1)
        return gdp.gated_delta_net_prefill(
            q.unflatten(-1, (H, K)),
            k.unflatten(-1, (H, U, K)),
            v.unflatten(-1, (H, U, V)),
            self.g,
            self.beta,
            self.ssm,
            self.starts,
            query_lens_cpu=self.lens,
        )


def exact_check(versions: list[str]) -> None:
    """Today's output kernel can autotune to another reduction order, so pin it
    to the 64-wide K tile the other versions use."""
    autotuner = tuner(chunk_o.chunk_fwd_kernel_o)
    configs = autotuner.configs
    autotuner.configs = [triton.Config({"BK": 64, "BV": 64}, num_warps=4, num_stages=2)]
    try:
        for seqs, tokens in ((1, 7), (1, 1000), (3, 277), (8, 64)):
            case = Case(seqs, tokens)
            ref_conv = case.conv.clone()
            ref = [x.clone() for x in case.run("today", ref_conv)] + [ref_conv]
            for version in versions:
                conv = case.conv.clone()
                got = [*case.run(version, conv), conv]
                changed = [int((a != b).sum()) for a, b in zip(got, ref)]
                largest = max((a - b).abs().max().item() for a, b in zip(got, ref))
                verdict = "same" if not any(changed) else f"max diff {largest:.2e}"
                print(
                    f"{seqs} x {tokens:<5} {version:<10} changed values: "
                    f"output {changed[0]}, state {changed[1]}, conv {changed[2]}"
                    f"  [{verdict}]"
                )
    finally:
        autotuner.configs = configs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", nargs="+", default=list(gdp.PREFILL_VERSIONS))
    parser.add_argument("--shapes", nargs="+", default=["1x1024", "1x8192", "2x8192"])
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--calls", type=int, default=5)
    parser.add_argument(
        "--tune-tokens",
        type=int,
        default=64,
        help="Prompt length on which today's kernels autotune (their first call).",
    )
    parser.add_argument("--joined-stages", type=int, default=3)
    args = parser.parse_args()
    if not on_gfx950():
        raise SystemExit("needs an MI350/MI355 (gfx950)")
    gdp_chunk_joined.LAUNCH["num_stages"] = args.joined_stages

    with torch.inference_mode():
        case = Case(1, args.tune_tokens)
        case.run("today", case.conv.clone())
        print(f"Picked by today's autotuner on {args.tune_tokens} tokens:")
        for name, kernel in (
            (
                "recurrence",
                chunk_delta_h.chunk_gated_delta_rule_fwd_kernel_h_blockdim64,
            ),
            ("output", chunk_o.chunk_fwd_kernel_o),
            ("kkt", chunk_scaled_dot_kkt.chunk_scaled_dot_kkt_fwd_kernel),
            ("w_u", wy_fast.recompute_w_u_fwd_kernel),
            ("merge", solve_tril.merge_16x16_to_64x64_inverse_kernel),
        ):
            print(f"  {name}: {tuner(kernel).best_config}")

        print("\nExact check against today")
        exact_check([v for v in args.versions if v != "today"])

        print("\nTime per layer, median ms (min-max)")
        for shape in args.shapes:
            case = Case(*map(int, shape.split("x")))
            conv = case.conv.clone()
            times: dict[str, list[float]] = {v: [] for v in args.versions}
            for version in args.versions:
                for _ in range(3):
                    case.run(version, conv)
            for i in range(args.rounds):
                # Alternate the order so drift does not favor one version.
                for version in args.versions[:: -1 if i % 2 else 1]:
                    torch.accelerator.synchronize()
                    start = time.perf_counter()
                    for _ in range(args.calls):
                        case.run(version, conv)
                    torch.accelerator.synchronize()
                    times[version].append(
                        (time.perf_counter() - start) * 1e3 / args.calls
                    )
            base = statistics.median(times[args.versions[0]])
            for version, t in times.items():
                median = statistics.median(t)
                print(
                    f"{shape:<8} {version:<10} {median:7.3f} "
                    f"({min(t):.3f}-{max(t):.3f})  {base / median:.2f}x"
                )


if __name__ == "__main__":
    main()
