# SPDX-License-Identifier: Apache-2.0
"""Check the parsed serving rows on CPU or compare cold-start generated code."""

import argparse
import os
import site
import subprocess
import sys
from pathlib import Path

import yaml
from mi_stack import PROFILE, ROOT, resolve, verify


def check_variants(rows):
    """Only the listed switches and the W2 memory budget may change."""
    variants = {
        "tp1-c16-full": (
            "tp1-c16",
            dict(
                MI_W2_SKIP="1",
                DENSE_PREFETCH="1",
                ROUTE_GLUE="flydsl",
                GFX950_EXPERT_STREAM="1",
            ),
        ),
        "tp1-c64-full": ("tp1-c64-w2", dict(GFX950_EXPERT_STREAM="1")),
        "tp1-c8-fix": (
            "tp1-c8",
            dict(
                PROMPT_STEPS="0",
                MI_W2_SKIP="1",
                SUM_NORM="1",
                W1_ACT="1",
                GDP_CONV_WINDOW="1",
                WINDOW_CONV="flydsl",
            ),
        ),
        "tp1-c1-w2": ("tp1-c1", dict(MI_W2_SKIP="1", W1_ACT="1")),
        "tp1-8k-full": ("tp1-8k", dict(GFX950_EXPERT_STREAM="1", SPLIT_ENCODE="1")),
    }
    for name, (parent, changes) in variants.items():
        base = rows[parent]
        env = base["env"] | {"VLLM_ROCM_ML5_" + k: v for k, v in changes.items()}
        expected = base | {"env": env}
        if parent in ("tp1-c16", "tp1-c8"):
            config = f"profiles/stack/{parent.removeprefix('tp1-')}-w2.yaml"
            original = yaml.safe_load((ROOT / base["config"]).read_bytes())
            assert yaml.safe_load((ROOT / config).read_bytes()) == original | {
                "kv-cache-memory-bytes": 188 << 30
            }, name
            expected["config"] = config
        elif parent == "tp1-c1":
            args = list(base["extra_args"])
            args[args.index("--kv-cache-memory-bytes") + 1] = str(188 << 30)
            expected["extra_args"] = args
        assert rows[name] == expected, name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore-root", type=Path)
    args = parser.parse_args()
    recipe = yaml.safe_load(PROFILE.read_bytes())
    verify(ROOT, recipe["sha256"])
    check_variants(recipe["rows"])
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
    for name, row in recipe["rows"].items():
        runtime, flags, command = resolve(recipe, name, args.restore_root)
        # Restore lacks this setting. Clear inherited values on that runtime.
        expected = None if "runtime" in row else "0"
        assert flags["VLLM_ROCM_ML5_ROUTE_SMALL"] == expected, name
        render = [sys.executable, "-B", str(ROOT / "tools/mi_stack.py"), name]
        if "runtime" in row:
            render.extend(["--restore-root", str(runtime)])
        script = subprocess.check_output(render, text=True)
        raw = subprocess.check_output(
            [
                "bash",
                "-euc",
                script + '\nprintf "%s\\0" "${STACK_SERVE[@]}"; printf "\\0"; env -0',
            ],
            env={"PATH": os.environ["PATH"], **dict.fromkeys(flags, "stale")},
        )
        cmd, values = raw.decode().split("\0\0", 1)
        assert cmd.split("\0") == command
        env = dict(s.split("=", 1) for s in values.split("\0") if s)
        assert env["PYTHONPATH"] == str(runtime)
        for key, value in flags.items():
            assert env.get(key) == (
                None if value is None else value.replace("@SRC@", str(runtime))
            ), key
        split = flags["VLLM_ROCM_ML5_SPLIT_ENCODE"]
        tables = flags["VLLM_ROCM_ML5_HOST_GDP_TABLES"]
        assert split == str(int(name == "tp1-8k-full"))
        assert tables == "0"
        if name == "tp2-8k":
            # RC4 needs d7e51ddd12 on both TP ranks.
            assert flags["VLLM_ROCM_ML5_SHORT_PROMPT_FIX"] == "1"
            assert flags["VLLM_ROCM_ML5_TP2_PREFILL_WARMUP"] == "1"
            assert "vllm/v1/worker/gpu/warmup.py" in recipe["sha256"]
        parsed = cli.parse_args(command[4:])
        validate_parsed_serve_args(parsed)
        assert parsed.enable_prefix_caching is False
        assert parsed.tensor_parallel_size == row["tp"]
        assert parsed.speculative_config["num_speculative_tokens"] == row["mtp"]
        if name.startswith(("tp1-c8", "tp1-c16", "tp1-c64")):
            assert parsed.scheduler_cls.endswith(".BoundedAdmissionScheduler")
        if name.startswith("tp1-"):
            skip = name in {
                "tp1-c64-w2",
                "tp1-c16-full",
                "tp1-c64-full",
                "tp1-c8-fix",
                "tp1-c1-w2",
            }
            assert flags["VLLM_ROCM_ML5_MI_W2_SKIP"] == str(int(skip)), name
            assert parsed.kv_cache_memory_bytes == (188 if skip else 192) << 30, name
        print("PASS", name, "pinned runtime, CLI, environment, TP and MTP")
    if "tp1-c64-w2" in recipe["rows"]:
        rows = recipe["rows"]
        stream = "VLLM_ROCM_ML5_GFX950_EXPERT_STREAM"
        assert recipe["env"][stream] == "0"
        for base in ("tp1-8k", "tp1-c64"):
            assert rows[base + "-xs"] == rows[base] | {
                "env": rows[base]["env"] | {stream: "1"}
            }
        for key, row in rows.items():
            value = (recipe["env"] | row["env"])[stream]
            if key == "restore-c1-assist":
                assert value is None
            else:
                streaming = key in {
                    "tp1-8k-xs",
                    "tp1-c64-xs",
                    "tp1-c16-full",
                    "tp1-c64-full",
                    "tp1-8k-full",
                }
                assert value == str(int(streaming)), key
        assert rows["tp1-c64-w2"] == rows["tp1-c64"] | {
            "config": "profiles/stack/c64-w2.yaml",
            "env": rows["tp1-c64"]["env"] | {"VLLM_ROCM_ML5_MI_W2_SKIP": "1"},
        }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    if "--compare-kernels" in sys.argv:
        from mi_generated import main as compare

        sys.exit(compare())
    main()
