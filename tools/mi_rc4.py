# SPDX-License-Identifier: Apache-2.0
"""Verify the RC4 sources and print a Bash launch array. Never starts a server.

python3 -B tools/mi_rc4.py [ROW] [--root CHECKOUT] [--profile MANIFEST]
"""

import argparse
import hashlib
import shlex
from pathlib import Path

import yaml

P = "VLLM_ROCM_ML5_"


def verify(root, recipe):
    for path, digest in recipe["sha256"].items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"RC4 checksum mismatch for {path}")


def resolve(root, recipe, key):
    verify(root, recipe)
    row = recipe["rows"][key]
    if "runtime" in row or "restore" in key or key == "tp1-c8-fix":
        raise ValueError("Excluded RC4 row")
    flags = recipe["env"] | row["env"]
    for flag in (
        "SHORT_PROMPT_FIX",
        "SHORT_GDP_PREFILL",
        "GFX950_GDP_PREFILL",
        "PIN_INDUCTOR_CONFIGS",
    ):
        if flags[P + flag] != "1":
            raise ValueError(f"Release fix is off: {flag}")
    if flags[P + "ROUTE_SMALL"] != "0":
        raise ValueError("ROUTE_SMALL failed mi-g01-02 and stays off")
    if flags[P + "TOKEN_MQA"] != ("flydsl" if key == "tp1-c64" else None):
        raise ValueError("TOKEN_MQA runs only on tp1-c64, with the exact fallback")
    if key == "tp1-c8" and any(
        flags[P + flag] != "0"
        for flag in (
            "PROMPT_STEPS",
            "PREFILL_GRAPH_4K",
            "MI_W2_SKIP",
            "SUM_NORM",
            "W1_ACT",
            "GDP_CONV_WINDOW",
        )
    ):
        raise ValueError("Keep the c8 regression variant off")
    if flags["NC_A7_SKIP"] is not None:
        raise ValueError("Skip must be unset")
    if row["config"] not in recipe["sha256"]:
        raise ValueError("Unpinned serving config")
    argv = [
        "python3",
        "-B",
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        recipe["model"],
        "--host",
        "127.0.0.1",
    ]
    argv += [
        "--config",
        str(root / row["config"]),
        "--jit-monitor-verbose",
        *row["extra_args"],
    ]
    if (
        argv.count("--no-enable-prefix-caching") != 1
        or "--enable-prefix-caching" in argv
    ):
        raise ValueError("Prefix caching must be disabled")
    return flags, argv


def main():
    here = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("row", nargs="?")
    ap.add_argument("--root", type=Path, default=here)
    ap.add_argument("--profile", type=Path)
    a = ap.parse_args()
    root = a.root.resolve()
    recipe = yaml.safe_load(
        (a.profile or root / "profiles/rc/mi-released-rc4.yaml").read_bytes()
    )
    if a.row is None:
        for key in recipe["rows"]:
            resolve(root, recipe, key)
        print(recipe["candidate"], *recipe["rows"])
        return
    a.row = recipe["aliases"].get(a.row, a.row)
    if a.row not in recipe["rows"]:
        ap.error("rows: " + " ".join(recipe["rows"]))
    flags, argv = resolve(root, recipe, a.row)
    print("cd --", shlex.quote(str(root)))
    for key, value in flags.items():
        print(
            f"unset {key}"
            if value is None
            else f"export {key}={shlex.quote(value.replace('@SRC@', str(root)))}"
        )
    print(f"export PYTHONPATH={shlex.quote(str(root))}")
    print(f"RC4_SERVE=({shlex.join(argv)})")


if __name__ == "__main__":
    main()
