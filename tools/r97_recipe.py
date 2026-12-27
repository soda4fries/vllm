# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify the R9700 Burst recipe offline. Only --serve starts vLLM."""

import argparse
import hashlib
import os
import shlex
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "profiles/rc/r97-released-20261222.yaml"


def verify(files):
    for name, expected in files.items():
        with (ROOT / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"RC file mismatch: {name}")


def prepare():
    recipe = yaml.safe_load(RECIPE.read_text())
    verify(recipe["sha256"])
    # Retain device visibility, the harness audit path and per-run cache paths.
    env = dict(os.environ)
    for key, value in recipe["environment"].items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(ROOT), env.get("PYTHONPATH")))
    )
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        recipe["model"],
        "--config",
        recipe["config"],
        *recipe["extra_args"],
    ]
    return recipe, env, cmd


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--serve", action="store_true", help="Run in the staged ROCm image"
    )
    args = parser.parse_args()
    recipe, env, cmd = prepare()
    print(recipe["candidate"], recipe["image"], flush=True)
    print(shlex.join(cmd), flush=True)
    if args.serve:
        verify(recipe["extensions"])
        os.chdir(ROOT)
        os.execve(cmd[0], cmd, env)
