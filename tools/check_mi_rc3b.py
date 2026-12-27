# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only end-to-end RC3b launch checks. Never invoke the serve command."""

import os
import site
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import yaml
from mi_rc3 import RECIPE as RC3
from mi_rc3b import NO_PREFIX, ROOT, ROWS, load_recipe, resolve

RENDER = [sys.executable, "-B", str(ROOT / "tools/mi_rc3b.py")]


def render(name, expected):
    script = subprocess.check_output([*RENDER, name], text=True)
    raw = subprocess.check_output(
        [
            "bash",
            "-euc",
            script + '\nprintf "%s\\0" "${RC3B_SERVE[@]}"; printf "\\0"; env -0',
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


def check_consensus(env):
    from vllm.v1.worker.gpu.spec_decode.mtp import config

    spec = NS(
        use_multi_module_mtp=lambda: False,
        num_speculative_tokens=3,
        draft_model_config=NS(hf_config=NS(model_type="mistral_large5_mtp")),
    )
    with (
        patch.dict(os.environ, {k: v for k, v in env.items() if v is not None}),
        patch.object(config, "current_platform", NS(is_rocm=lambda: True)),
        patch.dict(sys.modules, {"vllm.platforms.rocm": NS(on_gfx950=lambda: True)}),
    ):
        os.environ.pop("NC_A7_SKIP", None)
        config.envs.disable_envs_cache()
        assert (
            config.MTPSpeculatorConfig.specialize(spec)
            is config._ConsensusMTPSpeculatorConfig
        )
        print("PASS ConsensusMTPSpeculator without skip")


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
    base = yaml.safe_load(RC3.read_bytes())
    recipe = load_recipe()
    assert recipe["image"] == base["image"] and recipe["model"] == base["model"]
    for excluded in ("tp1-restore-c1", "tp1-restore-c1-assist"):
        assert subprocess.run([*RENDER, excluded], capture_output=True).returncode
    for name in ROWS:
        row = recipe["rows"][name]
        source = "tp1-c1" if name == "tp1-c1-assist" else name
        original, old = resolve(base, source)
        env, argv = resolve(recipe, name)
        changes = {"VLLM_ROCM_ML5_TP1_PREFILL_WARMUP": "1" if row["tp"] == 1 else None}
        if name == "tp1-c1-assist":
            changes["VLLM_MISTRAL_MTP_SUFFIX_CONSENSUS"] = "1"
            check_consensus(env)
        assert env == original | changes and env["NC_A7_SKIP"] is None
        assert argv == old == render(name, env)
        assert row["prompts"] == (
            128 if name == "tp1-c1-assist" else base["rows"][name]["prompts"]
        )
        data = yaml.safe_load((ROOT / row["config"]).read_bytes())
        assert data["enable-prefix-caching"] is False
        args = parser.parse_args(argv[4:])
        validate_parsed_serve_args(args)
        assert args.enable_prefix_caching is False
        defaults(args, model)
        assert args.enable_prefix_caching is False
        assert args.host == "127.0.0.1" and args.jit_monitor_verbose
        assert args.tensor_parallel_size == row["tp"]
        assert args.speculative_config["num_speculative_tokens"] == row["mtp"]
        assert args.kv_cache_dtype == data["kv-cache-dtype"]
        print(f"PASS {name} CLI, env, MTP{row['mtp']}, prefix disabled")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if len(sys.argv) > 1:
        from mi_generated import main

        sys.exit(main())
    check()
