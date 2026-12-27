# SPDX-License-Identifier: Apache-2.0
"""Check R9700 stack rows with the real CLI, without a device or a server."""

import os
import site
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
G = "VLLM_ROCM_ML5_GFX1201_"


def main():
    assert __debug__
    sys.path.insert(0, str(ROOT))
    import torch

    import vllm

    assert torch.version.hip is torch.version.cuda is None
    vllm.__path__.append(str(Path(site.getsitepackages()[0]) / "vllm"))
    from vllm.entrypoints.cli.serve import ServeSubcommand
    from vllm.entrypoints.common.cli_args import validate_parsed_serve_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    cli = FlexibleArgumentParser(prog="vllm")
    ServeSubcommand().subparser_init(cli.add_subparsers(dest="subparser"))
    stacks = ROOT / "profiles/stack"
    data = yaml.safe_load((stacks / "r97-1224.yaml").read_bytes())
    assert set(data["rows"]) == {"late16-c16-pair", "released-c16"} | {
        f"{tier}-c1-{kind}"
        for tier in ("mixed", "released", "late16")
        for kind in ("weighted", "real-30")
    }
    for name, row in data["rows"].items():
        flags = data["env"] | row["env"]
        script = subprocess.check_output(
            [sys.executable, "-B", stacks / "render.py", name], text=True
        )
        raw = subprocess.check_output(
            [
                "bash",
                "-euc",
                script + '\nprintf "%s\\0" "${STACK_SERVE[@]}"; printf "\\0"; env -0',
            ],
            env={"PATH": os.environ["PATH"], **dict.fromkeys(flags, "stale")},
        )
        command, values = raw.decode().split("\0\0", 1)
        env = dict(s.split("=", 1) for s in values.split("\0") if s)
        for key, setting in flags.items():
            assert env.get(key) == (
                None if setting is None else setting.replace("@SRC@", str(ROOT))
            ), key
        parsed = cli.parse_args(command.split("\0")[4:])
        validate_parsed_serve_args(parsed)
        assert parsed.enable_prefix_caching is False
        assert parsed.tensor_parallel_size == row["tp"] == 2
        c1 = "-c1-" in name
        assert row["concurrency"] == (1 if c1 else 16)
        assert parsed.speculative_config["num_speculative_tokens"] == row["mtp"]
        assert row["mtp"] == (3 if c1 else 2)
        assert env["GPU_MAX_HW_QUEUES"] == "2"
        assert env["VLLM_ROCM_ML5_RDNA_DRAFT_EXACT"] == "1"
        assert env["VLLM_ROCM_GFX1201_CERTIFIED_HEAD"] == ("flydsl" if c1 else "off")
        for key in ("MOE_OVERLAP", "DRAFT_ROWS", "ROUTER_DECODE", "FAST_GATHER",
                    "DRAFT_WINNER"):
            assert env[G + key] == "1"
        for key in ("DRAFT_OVERLAP", "GREEDY_VERIFY", "ADAPT_ROWS", "ADAPT_SAMPLED"):
            assert env[G + key] == "0"
        for key in ("PAIR_REDUCE", "GDP_PANEL"):
            assert env[G + key] == str(int(c1))
        assert env[G + "MOE_OVERLAP_48"] == str(int(not c1))
        assert env[G + "GREEDY_GATHER"] == str(int(name != "released-c16"))
        if name.endswith("real-30"):
            assert (row["prompts"], row["output_tokens"]) == (30, 256)
        if name.endswith("weighted"):
            assert row["workload"] == "BetterBench 0.6.1 weighted"
        print("PASS", name, "pins, CLI, switches")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
