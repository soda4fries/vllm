# SPDX-License-Identifier: Apache-2.0
"""Verify the stack sources and print a Bash launch array without starting a server."""

import argparse
import hashlib
import shlex
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "profiles/stack/mi-1225.yaml"


def verify(root, pins):
    for path, digest in pins.items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Wrong runtime or changed file {root / path}")


def resolve(recipe, key, restore=None):
    row = recipe["rows"][key]
    runtime = ROOT
    if "runtime" in row:
        if restore is None:
            raise ValueError("Pass --restore-root pointing to stack/restore-1225b")
        runtime = Path(restore).resolve()
        verify(runtime, recipe["restore_runtime"]["sha256"])
    flags = recipe["env"] | row["env"]
    for flag in ("SHORT_PROMPT_FIX", "SHORT_GDP_PREFILL", "PIN_INDUCTOR_CONFIGS"):
        if flags["VLLM_ROCM_ML5_" + flag] != "1":
            raise ValueError(f"Missing {flag}")
    if flags.get("NC_A7_SKIP") is not None:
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
        "--config",
        str(ROOT / row["config"]),
        "--jit-monitor-verbose",
        *row["extra_args"],
    ]
    if (
        argv.count("--no-enable-prefix-caching") != 1
        or "--enable-prefix-caching" in argv
    ):
        raise ValueError("Prefix caching must be disabled")
    return runtime, flags, argv


def main():
    recipe = yaml.safe_load(PROFILE.read_bytes())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("row", nargs="?", choices=recipe["rows"])
    parser.add_argument("--restore-root", type=Path)
    args = parser.parse_args()
    verify(ROOT, recipe["sha256"])
    if not args.row:
        if args.restore_root:
            verify(args.restore_root, recipe["restore_runtime"]["sha256"])
        print("Verified", recipe["candidate"], len(recipe["sha256"]), "local pins")
        return
    runtime, flags, argv = resolve(recipe, args.row, args.restore_root)
    print("cd --", shlex.quote(str(runtime)))
    for key, value in flags.items():
        if value is None:
            print("unset", key)
        else:
            print(f"export {key}={shlex.quote(value.replace('@SRC@', str(runtime)))}")
    print(f"export PYTHONPATH={shlex.quote(str(runtime))}")
    print(f"STACK_SERVE=({shlex.join(argv)})")


if __name__ == "__main__":
    main()
