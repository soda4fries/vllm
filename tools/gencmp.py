# SPDX-License-Identifier: Apache-2.0
"""Per-rank generated kernel gate, adapted from verify-mi-stack/tools/gencmp.py.

Run gencmp.py A.log B.log for TP2. Compare the assignment name and body of
each async_compile.triton call, including user kernels with a numbered alias.
"""

import argparse
import ast
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

CALL = re.compile(r"\b(\w+)\s*=\s*async_compile\.triton\(")
SOURCE = re.compile(r"""\s*['"](\w+)['"]\s*,\s*r?('''|"{3})(.*?)\2""", re.S)
NORM = "triton_per_fused_1"
TAG = "[__output_code]"


def sources(path):
    if path.is_dir():
        for file in sorted(path.rglob("*.py")):
            rank = re.search(
                r"(?:^|/)rank[_-]?(\d+)(?:/|$)", str(file.relative_to(path))
            )
            yield int(rank[1]) if rank else 0, file.read_text()
        return
    text = path.read_text(errors="replace")
    if TAG not in text:
        yield 0, text
        return
    ranks = defaultdict(list)
    for line in text.splitlines():
        prefix, tag, source = line.partition(TAG)
        if tag:
            match = re.search(r"\[rank(\d+)\]", prefix)
            rank = int(match[1]) if match else 0
            ranks[rank].append(source.removeprefix(" "))
    for rank, lines in ranks.items():
        yield rank, "\n".join(lines)


def definitions(text, path, rank):
    calls = list(CALL.finditer(text))
    if len(calls) != text.count("async_compile.triton("):
        raise ValueError(f"Unrecognized kernel assignment in {path}, rank {rank}")
    for i, call in enumerate(calls):
        end = calls[i + 1].start() if i + 1 < len(calls) else len(text)
        match = SOURCE.match(text, call.end(), end)
        if not match or not re.search(r"^\s*def\s+\w+\s*\(", match[3], re.M):
            raise ValueError(f"Incomplete output for {call[1]}, rank {rank}")
        yield call[1], match[3]
    if not calls and re.search(r"^def \w+\(", text, re.M):
        for node in ast.parse(text).body:
            if isinstance(node, ast.FunctionDef) and (
                node.name.startswith("triton_")
                or any("triton.jit" in ast.unparse(d) for d in node.decorator_list)
            ):
                yield node.name, ast.unparse(node)


def manifest(path, tp=2):
    found = Counter()
    for rank, text in sources(Path(path)):
        for name, body in definitions(text, path, rank):
            code = "\n".join(
                line
                for line in body.splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            )
            digest = hashlib.sha256(code.encode()).hexdigest()
            found[rank, name, digest] += 1
    if {r for r, _, _ in found} != set(range(tp)):
        raise ValueError(f"Missing or extra ranks in {path}")
    for rank in range(tp):
        if tp == 2 and not any(r == rank and n == NORM for r, n, _ in found):
            raise ValueError(f"Missing {NORM} on rank {rank} in {path}")
    return found


def compare(control, candidate, tp=2):
    left, right = (manifest(p, tp) for p in (control, candidate))
    for rank in range(tp):
        counts = [
            Counter({(n, h): v for (r, n, h), v in side.items() if r == rank})
            for side in (left, right)
        ]
        a, b = counts
        print(
            f"rank {rank}: {a.total()} vs {b.total()} kernel definitions, "
            f"{len(a)} vs {len(b)} distinct"
        )
    if left != right:
        raise ValueError(
            f"GENCODE DIFFERENT. Only A: {list((left - right).items())[:6]}. "
            f"Only B: {list((right - left).items())[:6]}"
        )
    for (rank, name, digest), count in sorted(left.items()):
        print(rank, name, digest, count)
    print("PASS all generated kernels", sum(left.values()), "TP", tp)
    print("GENCODE SAME")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control")
    parser.add_argument("candidate")
    parser.add_argument("--tp", type=int, choices=[1, 2], default=2)
    args = parser.parse_args()
    compare(args.control, args.candidate, args.tp)
