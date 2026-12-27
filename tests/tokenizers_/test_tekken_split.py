# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import pickle
import random

import pytest
import tiktoken

from vllm.tokenizers import tekken_split

PIECES = [
    *("word ", "Word", " the", "a", " ", "  ", "\n", " \n", "\r\n", "\t", "'s", "/"),
    *("1234567", "12", ".", "...\n//", "́", " ́", "　", " "),
    *("你好", "ſ", "ǅ", "١٢", "\U0001f469‍\U0001f4bb"),
]


def make_encoding(pattern: str | None = None) -> tiktoken.Encoding:
    if pattern is None:
        (pattern,) = tekken_split._SAFE_PATTERNS
    ranks = {bytes([i]): i for i in range(256)}
    for token in (b"or", b"wor", b"word", b" t", b" th", b" the", b"  ", b"\n\n"):
        ranks[token] = len(ranks)
    return tiktoken.Encoding(
        "test", pat_str=pattern, mergeable_ranks=ranks, special_tokens={}
    )


@pytest.fixture
def small_parts(monkeypatch):
    monkeypatch.setattr(tekken_split, "_MIN_PART_CHARS", 3)


def test_same_token_ids(small_parts):
    rng = random.Random(0)
    reference, encoding = make_encoding(), make_encoding()
    assert tekken_split.enable_split_encode(encoding)
    num_cut = 0
    for _ in range(3000):
        text = "".join(rng.choices(PIECES, k=rng.randint(0, 60)))
        num_cut += len(tekken_split._split(text)) > 1
        assert encoding.encode_ordinary(text) == reference.encode_ordinary(text)
    assert num_cut > 2000


def test_parts_join_to_text(small_parts):
    text = "one two  three\nfour 5 six" * 9
    parts = tekken_split._split(text)
    assert len(parts) == tekken_split._MAX_PARTS
    assert "".join(parts) == text
    assert all(part[0] == " " for part in parts[1:])


def test_short_texts_stay_whole():
    assert len(tekken_split._split("word " * 1638)) == 1
    assert len(tekken_split._split("word " * 1639)) == 4


def test_text_without_cut_points(small_parts):
    text = "你好" * 5000
    assert tekken_split._split(text) == [text]


def test_unknown_pattern_is_refused():
    encoding = make_encoding(r"\w+|\W+")
    assert not tekken_split.enable_split_encode(encoding)
    assert "encode_ordinary" not in vars(encoding)


def test_failed_part_raises_the_error_of_the_whole_text(small_parts):
    class Panic(BaseException):
        pass

    calls = []

    def encode(text: str) -> list[int]:
        calls.append(text)
        if "bad" in text:
            raise Panic(len(text))
        return [0]

    parts = tekken_split._split("good text " * 20 + "bad " + "good text " * 20)
    assert tekken_split._encode_parts(encode, parts) is None
    assert sorted(calls) == sorted(parts)
    assert tekken_split._encode_parts(encode, ["a", " b"]) == [0, 0]

    encoding = make_encoding()
    encoding._core_bpe = None  # every encode fails
    tekken_split.enable_split_encode(encoding)
    with pytest.raises(AttributeError):
        encoding.encode_ordinary("good text " * 20)


def test_copies_encode_on_one_thread(small_parts):
    encoding = make_encoding()
    tekken_split.enable_split_encode(encoding)
    copy = pickle.loads(pickle.dumps(encoding))
    assert "encode_ordinary" not in vars(copy)
    text = "word the word " * 50
    assert copy.encode_ordinary(text) == encoding.encode_ordinary(text)


def test_works_after_fork(small_parts):
    encoding = make_encoding()
    tekken_split.enable_split_encode(encoding)
    text = "word the word " * 50
    expected = encoding.encode_ordinary(text)
    if (pid := os.fork()) == 0:
        same = all(encoding.encode_ordinary(text) == expected for _ in range(20))
        os._exit(0 if same and tekken_split._has_helpers else 1)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
