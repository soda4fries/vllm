# SPDX-License-Identifier: Apache-2.0
"""Compare per-rank TorchInductor output_code from two isolated cold starts."""

import argparse

from gencmp import compare, manifest, sources

__all__ = ["compare", "manifest", "sources", "main"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-kernels", nargs=2, required=True)
    parser.add_argument("--tp", type=int, choices=[1, 2], default=2)
    args = parser.parse_args()
    compare(*args.compare_kernels, args.tp)


if __name__ == "__main__":
    main()
