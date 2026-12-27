# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Apply the Strix server audit to the frozen Released+B recipe."""

import argparse
import runpy
from pathlib import Path

import yaml


def main():
    here = Path(__file__).resolve().parent
    rows = yaml.safe_load((here / "strix-released-rc.yaml").read_bytes())["rows"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("row", choices=rows)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    row = rows[args.row]
    text = args.log.read_text(errors="replace")
    startup = text.partition("Application startup complete")[0]
    if ("gfx1151 ML5 expert fork precedes the GDP input" in startup) != bool(
        row["mtp"]
    ):
        raise ValueError("Unexpected early fork dispatch")
    if "NemoChonk Dense MXFP" in text or "Unknown vLLM environment variable" in text:
        raise ValueError("Unexpected dense precision or unknown environment switch")
    runpy.run_path(str(here.parent / "evidence/audit.py"))["audit"](row, text, False)
    print("PASS dispatch and zero post-ready compile events in server log", args.row)


if __name__ == "__main__":
    main()
