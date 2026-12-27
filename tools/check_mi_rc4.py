# SPDX-License-Identifier: Apache-2.0
"""Check the candidate against the stack fixtures and parse each launch on CPU."""

import os
import site
import subprocess
import sys
from pathlib import Path

import yaml
from mi_rc4 import P, resolve

ROOT = Path(__file__).resolve().parents[1]


def check():
    sys.path.insert(0, str(ROOT))
    import torch

    import vllm

    assert torch.version.cuda is torch.version.hip is None
    assert Path(vllm.__file__).is_relative_to(ROOT)
    vllm.__path__.append(str(Path(site.getsitepackages()[0]) / "vllm"))
    from vllm.entrypoints.cli.serve import ServeSubcommand
    from vllm.entrypoints.common.cli_args import validate_parsed_serve_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    cli = FlexibleArgumentParser(prog="vllm")
    ServeSubcommand().subparser_init(cli.add_subparsers(dest="subparser"))
    data = yaml.safe_load((ROOT / "profiles/rc/mi-released-rc4.yaml").read_bytes())
    stack = yaml.safe_load((ROOT / "profiles/stack/mi-1225.yaml").read_bytes())
    sources = {
        "tp1-c1": "tp1-c1-w2",
        "tp1-c8": "tp1-c8",
        "tp1-c16": "tp1-c16-full",
        "tp1-c64": "tp1-c64-w2",
        "tp1-8k": "tp1-8k-full",
        "tp1-8k-addon": "tp1-8k-full",
        "tp2-8k": "tp2-8k",
        "tp1-c1-assist": "tp1-c1",
    }
    assert data["rows"].keys() == sources.keys()
    assert data["env"] == stack["env"]
    assert data["stack_vllm_tree"] == stack["vllm_tree"]
    for name, source in sources.items():
        row = data["rows"][name]
        base = stack["rows"][source]
        updates = {}
        if name == "tp1-c8":
            updates = {P + "PROMPT_STEPS": "0", P + "PREFILL_GRAPH_4K": "0"}
        if name == "tp1-8k-addon":
            updates = {P + "WRN_FAST": "flydsl", P + "TP1_PREFILL_FORK": "scan"}
        if name == "tp1-c1-assist":
            updates = {"VLLM_MISTRAL_MTP_SUFFIX_CONSENSUS": "1", "NC_A7_ROUTE": None}
            base = base | {"prompts": 128}
        assert row == base | {"env": base["env"] | updates}, name
        flags, command = resolve(ROOT, data, name)
        assert flags[P + "HOST_GDP_TABLES"] == "0"
        assert (
            flags[
                P + "TP2_PREFILL_WARMUP" if row["tp"] == 2 else P + "TP1_PREFILL_WARMUP"
            ]
            == "1"
        )
        if row["tp"] == 2:
            assert flags[P + "ZERO_RESIDUAL"] == "1"
        render = [sys.executable, "-B", ROOT / "tools/mi_rc4.py", name]
        script = subprocess.check_output(render, text=True)
        if source in data["aliases"] and name == data["aliases"][source]:
            assert subprocess.check_output(render[:-1] + [source], text=True) == script
        raw = subprocess.check_output(
            [
                "bash",
                "-euc",
                script + '\nprintf "%s\\0" "${RC4_SERVE[@]}"; printf "\\0"; env -0',
            ],
            env={"PATH": os.environ["PATH"], **dict.fromkeys(flags, "stale")},
        )
        cmd, values = raw.decode().split("\0\0", 1)
        assert cmd.split("\0") == command
        env = dict(s.split("=", 1) for s in values.split("\0") if s)
        assert env["PYTHONPATH"] == str(ROOT)
        for key, value in flags.items():
            assert env.get(key) == (
                None if value is None else value.replace("@SRC@", str(ROOT))
            ), key
        parsed = cli.parse_args(command[4:])
        validate_parsed_serve_args(parsed)
        assert parsed.enable_prefix_caching is False
        assert parsed.tensor_parallel_size == row["tp"]
        assert parsed.speculative_config["num_speculative_tokens"] == row["mtp"]
        if row["concurrency"] > 1:
            assert parsed.scheduler_cls.endswith(".BoundedAdmissionScheduler")
        if row["tp"] == 1:
            assert (
                parsed.kv_cache_memory_bytes
                == (188 if flags[P + "MI_W2_SKIP"] == "1" else 192) << 30
            )
        print("PASS", name, "from", source, "pins, environment and CLI")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    check()
