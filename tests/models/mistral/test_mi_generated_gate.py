# SPDX-License-Identifier: Apache-2.0
"""Never accept missing ranks, a renamed norm, or a changed Triton body."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def log(rank, name, n):
    source = (
        f"{name} = async_compile.triton('{name}', '''\n"
        f"@triton.jit\ndef {name}(x):\n    return x + {n}\n''', device_str='hip')"
    )
    return "".join(
        f"[rank{rank}]:V123 [__output_code] {s}\n" for s in source.splitlines()
    )


@pytest.mark.parametrize("gate", ["check_mi_stack", "check_mi_rc3b"])
def test_compare_all_ranks(tmp_path, gate):
    control, candidate = tmp_path / "a", tmp_path / "b"
    names = ("triton_per_fused_1", "triton_poi_fused_other_12")
    text = "".join(log(r, name, r) for r in range(2) for name in names)
    control.write_text(text)
    for i, data in enumerate(
        (
            text,
            text.replace("return x + 1", "return x + 2", 1),
            text.replace(names[0], "triton_generic_2"),
            text.replace(log(0, names[1], 0), ""),
            text.replace(log(1, names[1], 1), log(1, names[1], 3)),
            text.split("[rank1]")[0],
            "",
            text[:-30],
        )
    ):
        candidate.write_text(data)
        result = subprocess.run(
            [
                sys.executable,
                ROOT / f"tools/{gate}.py",
                "--compare-kernels",
                control,
                candidate,
                "--tp",
                "2",
            ],
            capture_output=True,
        )
        assert (result.returncode == 0) == (i == 0), result.stderr


@pytest.mark.parametrize("gate", ["check_mi_stack", "gencmp"])
def test_user_kernels(tmp_path, gate):
    def user(rank):
        return log(rank, "_relu2_mxfp8", rank).replace(
            "_relu2_mxfp8 =", "_relu2_mxfp8_0 ="
        )

    a, b = tmp_path / "a", tmp_path / "b"
    names = ("triton_per_fused_1", "triton_poi_other")
    text = "".join(user(r) + "".join(log(r, n, 3) for n in names) for r in range(2))
    a.write_text(text)
    command = [sys.executable, ROOT / f"tools/{gate}.py"]
    if gate != "gencmp":
        command.append("--compare-kernels")
    for i, candidate in enumerate(
        (
            text,
            text.replace(user(0), ""),
            text.replace(user(1), user(1) * 2),
            text.replace("return x + 1", "return x + 4"),
            text.replace("_relu2_mxfp8_0", "_relu2_mxfp8_1"),
            text.replace("'''", "''", 1),
            text.replace(names[0], "triton_renamed"),
        )
    ):
        b.write_text(candidate)
        proc = subprocess.run([*command, a, b], capture_output=True)
        assert (proc.returncode == 0) == (i == 0), proc.stderr
        if i == 0:
            assert b"_relu2_mxfp8_0" in proc.stdout
            assert b"GENCODE SAME" in proc.stdout
