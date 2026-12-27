# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate the frozen MI RC2 inputs and optionally print a Bash launch array."""

import argparse
import hashlib
import shlex
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "profiles/rc/mi-released-rc2.yaml"


def verify(recipe):
    for path in recipe["excluded_files"]:
        if (ROOT / path).exists():
            raise ValueError(
                f"Unexpected {path}. Use the frozen rc/mi-released-rc2 tree."
            )
    for path, expected in recipe["sha256"].items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"RC2 checksum mismatch for {path}")


def resolve(recipe, name):
    row = recipe["rows"][name]
    config = row["config"]
    if config not in recipe["sha256"]:
        raise ValueError(f"Unpinned config {config}")
    env = recipe["env"] | row["env"]
    if env["VLLM_ROCM_ML5_PIN_INDUCTOR_CONFIGS"] != "1":
        raise ValueError("RC2 requires the OP0 pin")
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
        str(ROOT / config),
        "--jit-monitor-verbose",
        *row.get("extra_args", []),
    ]
    return env, argv


def main():
    recipe = yaml.safe_load(RECIPE.read_bytes())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("row", nargs="?", choices=recipe["rows"])
    args = parser.parse_args()
    verify(recipe)
    if args.row is None:
        for name in recipe["rows"]:
            resolve(recipe, name)
        print(f"Verified {len(recipe['sha256'])} files and {len(recipe['rows'])} rows")
        return

    env, argv = resolve(recipe, args.row)
    for key, value in env.items():
        if value is None:
            print(f"unset {key}")
        else:
            value = value.replace("@SRC@", str(ROOT))
            print(f"export {key}={shlex.quote(value)}")
    print(f"export PYTHONPATH={shlex.quote(str(ROOT))}${{PYTHONPATH:+:$PYTHONPATH}}")
    print(f"RC2_SERVE=({shlex.join(argv)})")


if __name__ == "__main__":
    main()
