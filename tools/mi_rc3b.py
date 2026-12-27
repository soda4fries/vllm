# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate MI Released RC3b and optionally print one Bash launch array."""

import argparse
import shlex

import yaml
from mi_rc2 import ROOT, resolve, verify

RECIPE = ROOT / "profiles/rc/mi-released-rc3b.yaml"
ROWS = ("tp1-c1", "tp1-c1-assist", "tp1-c8", "tp1-c16", "tp1-c64", "tp1-8k", "tp2-8k")
NO_PREFIX = "--no-enable-prefix-caching"


def load_recipe():
    recipe = yaml.safe_load(RECIPE.read_bytes())
    verify(recipe)
    if recipe["precision"] != "Released" or set(recipe["rows"]) != set(ROWS):
        raise ValueError("Expected the seven Released rows")
    for name in ROWS:
        env, argv = resolve(recipe, name)
        if (
            argv[-1] != NO_PREFIX
            or argv.count(NO_PREFIX) != 1
            or "--enable-prefix-caching" in argv
            or env["VLLM_MISTRAL_MTP_SUFFIX_CONSENSUS"]
            != str(int(name == "tp1-c1-assist"))
            or env["VLLM_ROCM_ML5_TP1_PREFILL_WARMUP"]
            != ("1" if name.startswith("tp1-") else None)
            or env["VLLM_ROCM_ML5_TP2_PREFILL_WARMUP"]
            != ("1" if name.startswith("tp2-") else None)
            or "NC_A7_SKIP" not in env
            or env["VLLM_MISTRAL_MTP_SUFFIX_ASSIST"] != "0"
            or env["VLLM_ROCM_ML5_WRN_FAST"] is not None
            or any(v is not None for k, v in env.items() if k.startswith("NC_A7_"))
        ):
            raise ValueError(f"Invalid RC3b launch policy for {name}")
    baseline, base_args = resolve(recipe, "tp1-c1")
    assist, args = resolve(recipe, "tp1-c1-assist")
    if (
        assist != baseline | {"VLLM_MISTRAL_MTP_SUFFIX_CONSENSUS": "1"}
        or args != base_args
        or assist["VLLM_ROCM_ML5_MI_REGION_ATTN"] != "1"
        or assist["VLLM_ROCM_ML5_GFX950_CERTIFIED_HEAD"] != "flydsl"
        or assist["VLLM_ROCM_ML5_DRAFT_SHORTLIST"] != "1"
    ):
        raise ValueError("Invalid consensus-only stack")
    return recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("row", nargs="?", choices=ROWS)
    name = parser.parse_args().row
    recipe = load_recipe()
    if name is None:
        print(f"Verified {len(recipe['sha256'])} files and {len(ROWS)} RC3b rows")
        return

    env, argv = resolve(recipe, name)
    for key, value in env.items():
        if value is None:
            print(f"unset {key}")
        else:
            print(f"export {key}={shlex.quote(value.replace('@SRC@', str(ROOT)))}")
    print(f"export PYTHONPATH={shlex.quote(str(ROOT))}${{PYTHONPATH:+:$PYTHONPATH}}")
    print(f"RC3B_SERVE=({shlex.join(argv)})")


if __name__ == "__main__":
    main()
