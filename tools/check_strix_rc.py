# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate the lossless Strix RC with the actual CPU CLI parser."""

import os
import site
import subprocess
import sys
from pathlib import Path

import yaml


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions")
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    sys.path.insert(0, str(root))
    import torch

    import vllm

    assert torch.version.hip is torch.version.cuda is None
    assert Path(vllm.__file__).is_relative_to(root)
    vllm.__path__.append(str(Path(site.getsitepackages()[0]) / "vllm"))
    from vllm import envs
    from vllm.entrypoints.cli.serve import ServeSubcommand
    from vllm.entrypoints.common.cli_args import (
        FlexibleArgumentParser,
        validate_parsed_serve_args,
    )

    rc = yaml.safe_load(Path("profiles/rc/strix-released-rc.yaml").read_bytes())
    trunk = yaml.safe_load(Path("profiles/evidence/candidate.yaml").read_bytes())
    assert rc["base"].startswith("fe9b7fcacf")
    for k in ("vllm_tree", "image", "model", "release"):
        assert rc[k] == trunk[k]
    parser = FlexibleArgumentParser(prog="vllm")
    ServeSubcommand().subparser_init(parser.add_subparsers(dest="subparser"))
    assert set(rc["rows"]) == {
        "released-ar",
        "released-c1-forced",
        "released-c16-forced",
        "released-c1-general",
        "released-c1-code",
        "released-c16",
    }
    for name, row in rc["rows"].items():
        script = subprocess.check_output(
            [sys.executable, "-B", "profiles/rc/render.py", name], text=True
        )
        expected = trunk["env"] | trunk["rows"][name]["env"]
        depth = row["mtp"]
        expected.update(
            {
                "VLLM_ROCM_ML5_GFX1151_EARLY_FORK": str(int(bool(depth))),
                "VLLM_ROCM_ML5_MX4_FUSED_RELU2": str(int(bool(depth))),
                "VLLM_ROCM_RDNA_MX4_W4A16": "0",
                "VLLM_ROCM_ML5_MX4_WIDE": "0",
                "VLLM_ROCM_ML5_MX8_WIDE_GDP": "0",
            }
        )
        if depth:
            expected.update(
                VLLM_TRITON_FORCE_FIRST_CONFIG=None,
                VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE=None,
            )
        assert rc["env"] | row["env"] == expected
        raw = subprocess.check_output(
            [
                "bash",
                "-ec",
                script + r"""printf '%s\0' "${TRAIN_SERVE[@]}"; printf '\0'; env -0""",
            ],
            env={"PATH": os.environ["PATH"], **dict.fromkeys(expected, "stale")},
        )
        cmd, values = raw.decode().split("\0\0", 1)
        loaded = dict(v.split("=", 1) for v in values.split("\0") if v)
        for k, v in expected.items():
            assert loaded.get(k) == (
                v.replace("@SRC@", str(root)) if v is not None else None
            ), k
            if k.startswith("VLLM_") and v is not None:
                assert k in envs.environment_variables, k
        argv = cmd.split("\0")
        assert argv[4:6] == ["serve", rc["model"]]
        assert argv[-1] == "--no-enable-prefix-caching"
        args = parser.parse_args(argv[4:])
        validate_parsed_serve_args(args)
        assert args.enable_prefix_caching is False and args.tensor_parallel_size == 1
        assert args.compilation_config.inductor_compile_config["deterministic"]
        assert args.additional_config == {"rdna_mxfp8_panels": True}
        assert args.max_num_seqs == 16 and args.kv_cache_dtype == "fp8_ds_mla"
        spec = args.speculative_config or {}
        assert spec.get("num_speculative_tokens", 0) == depth
        assert spec.get("synthetic_acceptance_rates") == (
            [0.0] * depth if row["phase"] == "forced" else None
        )
        print("PASS", name, depth, "lossless, prefix off, deterministic")


if __name__ == "__main__":
    main()
