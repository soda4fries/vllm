# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only end-to-end RC3 launch checks. Never invoke the serve command."""

import os
import site
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import yaml
from mi_rc2 import RECIPE as RC2
from mi_rc3 import NO_PREFIX, ROOT, ROWS, load_recipe, resolve

RENDER = [sys.executable, "-B", str(ROOT / "tools/mi_rc3.py")]


def render(name, expected):
    script = subprocess.check_output([*RENDER, name], text=True)
    raw = subprocess.check_output(
        [
            "bash",
            "-euc",
            script + '\nprintf "%s\\0" "${RC3_SERVE[@]}"; printf "\\0"; env -0',
        ],
        env={"PATH": os.environ["PATH"], **dict.fromkeys(expected, "stale")},
    )
    command, values = raw.decode().split("\0\0", 1)
    env = dict(s.split("=", 1) for s in values.split("\0") if s)
    assert env["PYTHONPATH"] == str(ROOT)
    for key, value in expected.items():
        assert env.get(key) == (
            None if value is None else value.replace("@SRC@", str(ROOT))
        ), key
    return command.split("\0")


def check():
    sys.path.insert(0, str(ROOT))
    import torch

    import vllm

    assert torch.version.hip is torch.version.cuda is None
    assert Path(vllm.__file__).is_relative_to(ROOT)
    vllm.__path__.append(str(Path(site.getsitepackages()[0]) / "vllm"))
    from vllm.engine.arg_utils import EngineArgs
    from vllm.entrypoints.cli.serve import ServeSubcommand
    from vllm.entrypoints.common.cli_args import validate_parsed_serve_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    # main.py expands --config on the root parser before dispatching to serve.
    parser = FlexibleArgumentParser(prog="vllm")
    serve = ServeSubcommand().subparser_init(parser.add_subparsers(dest="subparser"))
    assert NO_PREFIX not in parser._option_string_actions
    assert NO_PREFIX in serve._option_string_actions
    model = NS(
        is_chunked_prefill_supported=True,
        is_prefix_caching_supported=True,
        runner_type="generate",
    )
    defaults = EngineArgs._set_default_chunked_prefill_and_prefix_caching_args
    rc2 = yaml.safe_load(RC2.read_bytes())
    recipe = load_recipe()
    assert recipe["image"] == rc2["image"] and recipe["model"] == rc2["model"]
    for excluded in ("tp1-restore-c1", "tp1-c1-assist", "tp1-restore-c1-assist"):
        assert subprocess.run([*RENDER, excluded], capture_output=True).returncode
    prefix = "VLLM_ROCM_ML5_"
    pair = {
        "MI_REGION_ATTN": "1",
        "GFX950_CERTIFIED_HEAD": "flydsl",
        "DRAFT_SHORTLIST": "1",
    }
    deltas = {
        "tp1-c1": pair,
        "tp1-c8": pair,
        "tp1-c64": {
            "TOKEN_MQA": "flydsl",
            "DENSE_PREFETCH": "1",
            "ROUTE_GLUE": "flydsl",
        },
        "tp2-8k": dict.fromkeys(
            ["TP2_PREFILL_WARMUP", "MI_REGION_ATTN", "INDEX_TOPK", "MQA_AHEAD"], "1"
        ),
    }
    for name in ROWS:
        row = recipe["rows"][name]
        original, old = resolve(rc2, name)
        env, argv = resolve(recipe, name)
        changes = {prefix + k: v for k, v in deltas.get(name, {}).items()}
        assert original | dict.fromkeys(env.keys() - original.keys()) | changes == env
        assert argv == [*old, NO_PREFIX] == render(name, env)
        data = yaml.safe_load((ROOT / row["config"]).read_bytes())
        assert data["enable-prefix-caching"] is False
        assert serve.parse_args(old[5:]).enable_prefix_caching is False
        before = parser.parse_args(old[4:])
        assert before.enable_prefix_caching is None
        defaults(before, model)
        assert before.enable_prefix_caching is True
        args = parser.parse_args(argv[4:])
        validate_parsed_serve_args(args)
        assert args.enable_prefix_caching is False
        defaults(args, model)
        assert args.enable_prefix_caching is False
        assert args.host == "127.0.0.1" and args.jit_monitor_verbose
        assert args.tensor_parallel_size == row["tp"]
        assert args.speculative_config["num_speculative_tokens"] == row["mtp"]
        assert args.kv_cache_dtype == data["kv-cache-dtype"]
        print(
            f"PASS {name} CLI, env, MTP{row['mtp']}, prefix None->True vs False->False"
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    check()
