# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Encode one long Tekken text on several threads.

After a second of decoding, the vocabulary has left the CPU caches, and an
8,192-token prompt takes 6 ms to encode instead of 3 ms. Tiktoken releases the
GIL while it encodes, so the text can be cut and its parts encoded at once.

The text is only cut between an ASCII letter and a space. In the patterns below
a match that contains an ASCII letter cannot contain a later space, lookaheads
before the letter stop at the letter, and there is no lookbehind. A match
therefore always ends at the cut, and the parts give the tokens of the whole.
"""

import os
import re
import threading
from collections.abc import Callable
from itertools import count
from queue import SimpleQueue

import tiktoken

# Split patterns for which the argument above was checked.
_SAFE_PATTERNS = frozenset(
    {
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*"
        r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+"
        r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
        r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    }
)
_MIN_PART_CHARS = 2048
# Texts of fewer parts gain less than waking the helpers is worth.
_MIN_PARTS = 4
_MAX_PARTS = 16
_NUM_HELPERS = min(7, (os.cpu_count() or 1) - 1)

_find_cut = re.compile("[A-Za-z] ").search
_jobs: SimpleQueue[Callable[[], None]] = SimpleQueue()
_has_helpers = False


def _help(jobs: SimpleQueue[Callable[[], None]]) -> None:
    while True:
        jobs.get()()


def _start_helpers() -> None:
    global _has_helpers
    _has_helpers = True
    for _ in range(_NUM_HELPERS):
        threading.Thread(
            target=_help, args=(_jobs,), name="tekken-encode", daemon=True
        ).start()


def _forget_helpers() -> None:
    global _jobs, _has_helpers
    _jobs = SimpleQueue()
    _has_helpers = False


# Threads do not survive a fork.
os.register_at_fork(after_in_child=_forget_helpers)


def _split(text: str) -> list[str]:
    """Cut `text` into at most `_MAX_PARTS` parts of similar length."""
    num_parts = min(len(text) // _MIN_PART_CHARS, _MAX_PARTS)
    if num_parts < _MIN_PARTS:
        return [text]
    size = len(text) // num_parts
    cuts = [0]
    for i in range(1, num_parts):
        if match := _find_cut(text, i * size, (i + 1) * size):
            cuts.append(match.start() + 1)
    cuts.append(len(text))
    return [text[start:end] for start, end in zip(cuts, cuts[1:])]


def _encode_parts(
    encode: Callable[[str], list[int]], parts: list[str]
) -> list[int] | None:
    """Encode `parts` on this thread and the helpers, or `None` on an error."""
    claim = count().__next__
    results: list[list[int] | None] = [None] * len(parts)
    finished: SimpleQueue[None] = SimpleQueue()

    def run() -> None:
        while (i := claim()) < len(parts):
            try:
                results[i] = encode(parts[i])
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException:  # a panic in tiktoken is not an Exception
                pass
            finished.put(None)

    if not _has_helpers:
        _start_helpers()
    for _ in range(min(len(parts) - 1, _NUM_HELPERS)):
        _jobs.put(run)
    # This thread takes every part that no helper has claimed, so a helper that
    # wakes up late costs nothing.
    run()
    for _ in parts:
        finished.get()

    token_ids: list[int] = []
    for result in results:
        if result is None:
            return None
        token_ids += result
    return token_ids


def enable_split_encode(encoding: tiktoken.Encoding) -> bool:
    """Let `encoding.encode_ordinary` use several threads for long texts.

    The override lives on the instance, so copies and pickles of `encoding`
    encode on one thread again.
    """
    if encoding._pat_str not in _SAFE_PATTERNS:
        return False
    if "encode_ordinary" in vars(encoding):
        return True

    encode = encoding.encode_ordinary

    def encode_ordinary(text: str) -> list[int]:
        parts = _split(text)
        if len(parts) > 1:
            token_ids = _encode_parts(encode, parts)
            if token_ids is not None:
                return token_ids
        # Also repeats a failed encode, for the error of the whole text.
        return encode(text)

    encoding.encode_ordinary = encode_ordinary
    if not _has_helpers:
        _start_helpers()
    return True
