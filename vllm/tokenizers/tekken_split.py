# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Encode one long text with a Tekken tokenizer on several threads.

Tiktoken releases the GIL while it encodes, so a long text can be cut and its
parts encoded at once.

The text is only cut between an ASCII letter and a space. In the patterns below
a match that contains an ASCII letter cannot contain a later space, lookaheads
before the letter stop at the letter, and there is no lookbehind. A match
therefore always ends at the cut, and the parts give the tokens of the whole.
"""

import os
import re
import threading
from collections.abc import Callable
from functools import partial
from itertools import count
from queue import SimpleQueue

from mistral_common.tokens.tokenizers.tekken import Tekkenizer

_LETTERS = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
)
_OTHERS = r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
# Split patterns for which the argument above was checked.
_SAFE_PATTERNS = frozenset(
    {
        _LETTERS + r"|\p{N}" + _OTHERS,
        _LETTERS + r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}" + _OTHERS,
    }
)
_MIN_PART_CHARS = 2048
# Texts of fewer parts gain less than waking the helpers costs.
_MIN_PARTS = 4
_MAX_PARTS = 16
_NUM_HELPERS = min(7, (os.cpu_count() or 1) - 1)

_find_cut = re.compile("[A-Za-z] ").search
_jobs: SimpleQueue[Callable[[], None]] = SimpleQueue()
_helpers_lock = threading.Lock()
_has_helpers = False


def _help(jobs: SimpleQueue[Callable[[], None]]) -> None:
    while True:
        jobs.get()()


def _start_helpers() -> None:
    global _has_helpers
    with _helpers_lock:
        if _has_helpers:
            return
        for _ in range(_NUM_HELPERS):
            threading.Thread(
                target=_help, args=(_jobs,), name="tekken-encode", daemon=True
            ).start()
        _has_helpers = True


def _forget_helpers() -> None:
    global _jobs, _helpers_lock, _has_helpers
    _jobs = SimpleQueue()
    _helpers_lock = threading.Lock()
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


def _split_encode(tokenizer: Tekkenizer, s: str, bos: bool, eos: bool) -> list[int]:
    """`Tekkenizer.encode` with the parts of `s` encoded on several threads."""
    parts = _split(s)
    if len(parts) > 1:
        # The vocabulary has no special tokens, so `encode_ordinary` returns the
        # ids that `Tekkenizer.encode` offsets.
        token_ids = _encode_parts(tokenizer._model.encode_ordinary, parts)
        if token_ids is not None:
            offset = tokenizer.num_special_tokens
            return [
                *[tokenizer.bos_id] * bos,
                *[t + offset for t in token_ids],
                *[tokenizer.eos_id] * eos,
            ]
    # Also repeats a failed encode, for the error of the whole text.
    return type(tokenizer).encode(tokenizer, s, bos, eos)


def enable_split_encode(tokenizer: Tekkenizer) -> None:
    """Let `tokenizer.encode` use several threads for long texts.

    Does nothing if the tokenizer's split pattern is not one of
    `_SAFE_PATTERNS` or there is a single CPU.
    """
    # mistral_common exposes neither the pattern nor the tiktoken encoding.
    if _NUM_HELPERS > 0 and tokenizer._model._pat_str in _SAFE_PATTERNS:
        tokenizer.encode = partial(_split_encode, tokenizer)  # type: ignore[method-assign]
