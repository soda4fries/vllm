# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check a fresh Strix server log after the first sweep and again after timing."""

import argparse
import re
from pathlib import Path

import yaml


def audit(row, text, tree):
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    startup, marker, tail = text.partition("Application startup complete")
    if not marker or not tail.strip() or "Application startup complete" in tail:
        raise ValueError("Expected one ready server with subsequent request evidence")
    if not re.search(r'POST /v1/\S+ HTTP/\S+" 200', tail):
        raise ValueError("No successful post-ready request logged")
    required = ["Kernel JIT monitor activated", "jit_monitor_verbose=True"]
    tier = Path(row["config"]).stem.split("-")[0]
    count = {"mixed": 128, "late16": 141, "released": 161}[tier]
    if dense_map := row["env"].get("VLLM_ROCM_ML5_MIXED_MAX"):
        if dense_map == "mx6g5" and tier == "released":
            count = 41
            required.append("Strix Mixed-max map mx6g5: 200 matrices")
        elif dense_map == "mx6" and tier == "mixed":
            count = 40
            required.append("Strix Mixed-max map mx6: ")
        else:
            raise ValueError(f"Unsupported map and tier: {dense_map}, {tier}")
    required.append(f"Lossless pack: {count} matrices")
    if tier == "mixed":
        required.extend(
            ["GDP-in=32 MXFP4 dense=8 MXFP4", "Strix MXFP4 wide, cached GDP panels="]
        )
    if tier == "late16":
        required.extend(["GDP-in=19 MXFP8", "Strix MX8 GDP M=2048 wide_expand"])
    count = 61 if row["mtp"] == 1 else 58
    sweep = (
        f"completed {count} prefill steps, single M1-48, "
        "wide aligned and tail through M8177"
    )
    if startup.count(sweep) != 1:
        raise ValueError("Expected one complete projection sweep before ready")
    if row["mtp"]:
        if not re.search(
            r"RDNA exact draft kernels: [1-9]\d* norms, [1-9]\d* activations", startup
        ):
            raise ValueError("Missing eager draft registration before ready")
        for token in (
            "Strix draft warm-up completed M1-4 and ReLU2",
            "Using gfx1151 pipelined sparse MQA decode",
        ):
            if token not in startup:
                raise ValueError(f"Missing before ready {token}")
        d = 47 if row["mtp"] == 1 else 4
        required += [
            f"completed {d} drain steps",
            "Using gfx1151 K-major W2 zero-skip",
            "Using gfx1151 packed MXFP4 expert scales",
            "Using gfx1151 BF16 ML5 routers at 1-4 rows",
            "gfx1151 ML5 routed experts replay beside the mixer",
            "gfx1151 draft shortlist:",
            "gfx1151 certified head:"
            if "released" in row["config"]
            else "gfx1151 certified MX8 head:",
        ]
        if tree and row["mtp"] == 3 and row["phase"] != "forced":
            required.append("gfx1151 ML5 four-row draft tree is live")
    # The v3 arm must actually run on each parity and timing leg.
    gfx = "VLLM_ROCM_ML5_GFX1151_"
    if row["env"].get(gfx + "ADAPT_ROWS") == "1":
        required.append("gfx1151 ML5 adaptive verify rows are live")
    if row["env"].get(gfx + "GDP_STATELOG") == "1":
        required.extend(
            f"gfx1151 GDP state log serves windows of {n} rows" for n in (2, 3, 4)
        )
    if row["env"].get(gfx + "DRAFT_OVERLAP") == "1":
        required.append("gfx1151 ML5 draft experts replay beside the attention")
    for token in required:
        if token not in text:
            raise ValueError(f"Missing dispatch or monitoring evidence {token}")
    match = re.search(
        r"^.*(?:during inference:|autotuning benchmark|JIT compil|compiling a graph|"
        r"starting torch\.compile|Traceback \(most recent call last\)).*$",
        tail,
        re.I | re.M,
    )
    if match:
        raise ValueError(match.group(0))


if __name__ == "__main__":
    manifest = yaml.safe_load(Path(__file__).with_name("candidate.yaml").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("row", choices=manifest["rows"])
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    audit(
        manifest["rows"][args.row],
        args.log.read_text(errors="replace"),
        manifest["candidate"].endswith("-tree"),
    )
    print("PASS dispatch and zero post-ready compile events in server log", args.row)
