# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The 65536-token proposal vocabulary of the gfx1201 TP2 MTP draft head.

The draft head keeps only the lm_head rows of these token IDs, split equally
between the two TP ranks, and its logits are scattered back into the full
vocabulary with -inf elsewhere, so greedy and probabilistic drafting and the
rejection sampler keep their token IDs.
"""

import hashlib
import json
from pathlib import Path

import torch

VOCAB_PATH = Path(__file__).with_name("draft_vocab_gfx1201.json")
VOCAB_SHA256 = "1604bb31e7b85c5962e4d9ba65298100b7e07f9f010b82d438656d8958be0b25"


def load_draft_vocab(path: Path, vocab_size: int) -> torch.Tensor:
    """Sorted unique token IDs, half below `vocab_size // 2` and half above."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != VOCAB_SHA256:
        raise ValueError(f"Unexpected draft vocabulary file {path}")
    ids = json.loads(data)
    half = len(ids) // 2
    if (
        not ids
        or len(ids) % 128
        or ids != sorted(set(ids))
        or ids[0] < 0
        or ids[-1] >= vocab_size
        or not ids[half - 1] < vocab_size // 2 <= ids[half]
    ):
        raise ValueError("Need sorted unique draft IDs, equally split across TP2.")
    return torch.tensor(ids, dtype=torch.long)


def expand_draft_logits(
    logits: torch.Tensor, ids: torch.Tensor, vocab_size: int
) -> torch.Tensor:
    out = logits.new_full((*logits.shape[:-1], vocab_size), -torch.inf)
    return out.index_copy_(-1, ids, logits)
