# SPDX-License-Identifier: Apache-2.0
"""Verify the R9700 queue implementation against the pinned 0510 Git objects."""

import ast
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TRAIN = "23bc5c3aa6dc92d6754781d136d4ee8af4467157"
AMD = "vllm/models/mistral/mistral_large5/amd"


def train(path):
    return subprocess.check_output(["git", "show", f"{TRAIN}:{path}"], cwd=ROOT)


def functions(source):
    lines = source.splitlines(keepends=True)
    return {
        node.name: b"".join(lines[node.lineno - 1 : node.end_lineno])
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef)
    }


def main():
    for name in ("model.py", "gfx1201_overlap.py", "mxfp4_routed_experts.py"):
        path = f"{AMD}/{name}"
        current = (ROOT / path).read_bytes()
        if name == "mxfp4_routed_experts.py":
            # d56-r97-c16-b 869497d593 adds one shared-scratch safety check.
            pinned = subprocess.check_output(
                ["git", "hash-object", path], cwd=ROOT, text=True
            ).strip()
            assert pinned == "6298652d6d709d36a62784ee3938c0a770a72753"
            start = current.index(b"        # Scratch comes from")
            end = current.index(b"        clamp =", start)
            current = current[:start] + current[end:]
            print("PASS pinned side-stream scratch guard, comparing remaining bytes")
        assert current == train(path), path
        print("PASS byte-identical", path)
    path = f"{AMD}/moe.py"
    expected = functions(train(path))
    actual = functions((ROOT / path).read_bytes())
    for fn in (
        "_mark",
        "_late_fork",
        "_late_join_inplace",
        "_register_side_stream",
        "mark",
        "late_fork",
        "local_route",
        "_use_side_stream",
    ):
        assert actual[fn] == expected[fn], fn
        print("PASS byte-identical", fn)

    path = "profiles/train/candidate.yaml"
    previous = yaml.safe_load(train(path))
    current = yaml.safe_load((ROOT / path).read_bytes())
    assert current["rows"] == previous["rows"]
    for row in current["rows"].values():
        flags = current["env"] | row["env"]
        for key in ("MOE_OVERLAP_48", "DRAFT_OVERLAP"):
            assert flags["VLLM_ROCM_ML5_GFX1201_" + key] == "0"
    print("PASS 0510 rows and disabled draft and 48-row extensions")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    main()
