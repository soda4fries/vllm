# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Balanced TP2 vocabulary selection for the ML5 proposal head."""

import hashlib
import json
from pathlib import Path

import torch

from vllm.distributed.communication_op import tensor_model_parallel_all_gather
from vllm.triton_utils import tl, triton

DRAFT_VOCAB_SHA256 = "1604bb31e7b85c5962e4d9ba65298100b7e07f9f010b82d438656d8958be0b25"


def load_draft_vocab(
    path: str, vocab_size: int, rank: int, *, expected_sha256: str | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return global proposal IDs and this rank's offsets in the source shard."""
    data = Path(path).read_bytes()
    if (
        expected_sha256 is not None
        and hashlib.sha256(data).hexdigest() != expected_sha256
    ):
        raise ValueError(f"Draft vocabulary SHA256 mismatch on TP rank {rank}")
    ids = json.loads(data)
    shard = vocab_size // 2
    if (
        not isinstance(ids, list)
        or not ids
        or len(ids) % 128
        or vocab_size % 128
        or any(type(i) is not int for i in ids)
        or ids != sorted(set(ids))
        or ids[0] < 0
        or ids[-1] >= vocab_size
        or not ids[len(ids) // 2 - 1] < shard <= ids[len(ids) // 2]
    ):
        raise ValueError("Need sorted unique draft IDs, equally split across TP2.")
    global_ids = torch.tensor(ids, dtype=torch.long)
    return global_ids, global_ids.chunk(2)[rank] - rank * shard


def expand_draft_logits(
    logits: torch.Tensor, ids: torch.Tensor, vocab_size: int
) -> torch.Tensor:
    # Preserve token IDs and the full rejection sampler layout for both
    # greedy and probabilistic drafting.
    out = logits.new_full((*logits.shape[:-1], vocab_size), -torch.inf)
    return out.index_copy_(-1, ids, logits)


@triton.jit
def _local_best(Logits, Records, stride, N: tl.constexpr, BLOCK: tl.constexpr):
    """Per row: this rank's best score, its index, the second score and the sum of
    exp(score - best). NaN reads as -inf and ties keep the first index."""
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    best = tl.full((1,), float("-inf"), tl.float32)
    second = tl.full((1,), float("-inf"), tl.float32)
    mass = tl.zeros((1,), tl.float32)
    index = tl.zeros((1,), tl.int32)
    for start in tl.static_range(0, N, BLOCK):
        x = tl.load(Logits + row * stride + start + col).to(tl.float32)
        x = tl.where(x != x, float("-inf"), x)
        at = tl.argmax(x, axis=0)
        top = tl.max(x, axis=0)
        rest = tl.max(tl.where(col == at, float("-inf"), x), axis=0)
        new = tl.maximum(best, top)
        second = tl.where(top > best, tl.maximum(best, rest), tl.maximum(second, top))
        part = tl.sum(tl.exp(x - top), axis=0)
        mass = tl.where(start == 0, part, mass * tl.exp(best - new))
        mass += tl.where(start == 0, 0.0, part * tl.exp(top - new))
        index = tl.where(top > best, start + at, index)
        best = new
    out = Records + row * 4
    one = tl.arange(0, 1)
    tl.store(out + one, best)
    tl.store(out + 1 + one, index.to(tl.float32, bitcast=True))
    tl.store(out + 2 + one, second)
    tl.store(out + 3 + one, mass)


@triton.jit(do_not_specialize=["rows"])
def _pick(Records, Vocab, Out, rows, half):
    row = tl.program_id(0)
    first, last = Records + row * 4, Records + (rows + row) * 4
    peer = tl.load(last) > tl.load(first)
    index = tl.load(tl.where(peer, last, first) + 1).to(tl.int32, bitcast=True)
    tl.store(Out + row, tl.load(Vocab + tl.where(peer, half, 0) + index))


def local_best(logits: torch.Tensor) -> torch.Tensor:
    """[rows, 4] FP32 records of a [rows, vocab / 2] shard, see `_local_best`."""
    rows, half = logits.shape
    records = logits.new_empty((rows, 4), dtype=torch.float32)
    _local_best[(rows,)](logits, records, logits.stride(0), half, 4096, num_warps=8)
    return records


def greedy_draft_ids(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """The argmax of `expand_draft_logits` over both ranks, from 16 bytes per row."""
    rows, half = logits.shape
    records = tensor_model_parallel_all_gather(local_best(logits), dim=0)
    out = torch.empty(rows, dtype=torch.int64, device=logits.device)
    _pick[(rows,)](records, ids, out, rows, half, num_warps=1)
    return out
