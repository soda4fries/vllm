# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the R9700 RC4 checkout and print Bash settings. Never starts a server."""

import argparse
import hashlib
import shlex
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def verify(files):
    for path, expected in files.items():
        with (ROOT / path).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"RC4 checksum mismatch for {path}")


def main():
    profile = yaml.safe_load(Path(__file__).with_name("r97-released-rc4.yaml").read_bytes())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("row", nargs="?", choices=profile["rows"])
    parser.add_argument(
        "--extensions", action="store_true", help="Check staged binaries"
    )
    args = parser.parse_args()
    verify(profile["sha256"])
    if args.extensions:
        if "extensions" not in profile:
            parser.error("This profile has no staged extension checksums")
        verify(profile["extensions"])
    for path in profile.get("excluded_files", []):
        if (ROOT / path).exists():
            raise ValueError(f"Unexpected source {path}")
    if not args.row:
        print(profile["candidate"], *profile["rows"])
        return

    row = profile["rows"][args.row]
    config = row["config"]
    if config not in profile["sha256"]:
        raise ValueError(f"Unpinned config {config}")
    print(f"cd -- {shlex.quote(str(ROOT))}")
    for key, value in (profile["env"] | row["env"]).items():
        if value is None:
            print(f"unset {key}")
        else:
            value = value.replace("@SRC@", str(ROOT))
            print(f"export {key}={shlex.quote(value)}")
    paths = [str(ROOT), *(str(ROOT / p) for p in row.get("pythonpath", []))]
    print(
        f"export PYTHONPATH={shlex.quote(':'.join(paths))}${{PYTHONPATH:+:$PYTHONPATH}}"
    )
    config_host = yaml.safe_load((ROOT / config).read_bytes()).get("host")
    host = [] if config_host == "127.0.0.1" else ["--host", "127.0.0.1"]
    cmd = [
        "python3",
        "-B",
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        profile["model"],
        *host,
        "--config",
        str(ROOT / config),
        "--jit-monitor-verbose",
        *row.get("extra_args", []),
    ]
    print(f"STACK_SERVE=({shlex.join(cmd)})")


if __name__ == "__main__":
    main()
