# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU check of the c1 window kernels against a plain Python model of the buffers."""

import os
import site
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    sys.path.insert(0, str(ROOT))
    import torch

    import vllm

    assert torch.version.cuda is torch.version.hip is None
    vllm.__path__.append(str(Path(site.getsitepackages()[0]) / "vllm"))
    from vllm.models.mistral.mistral_large5.amd import gfx950_c1_window as cw

    gen = torch.Generator().manual_seed(0)
    cap, long = 6, torch.int64

    def rand(high, *shape, dtype=torch.int32):
        return torch.randint(1, high, shape, dtype=dtype, generator=gen)

    # The served TP2 and TP1 geometries, with a shorter slot row.
    for layout in (
        cw.Layout(16, 135168, 384, 352, 64, 6, 476),
        cw.Layout(16, 131072, 1408, 94, 64, 22, 1076),
    ):
        stride, state, page, pages, fine, split, spread = layout
        wide = pages * split
        for n, prompt, blocks in ((5, 5, 1), (page - 2, 9, 2), (3 * page + 61, 7, 4)):
            slot = 3
            done, last = rand(9, cap), rand(9999, cap, 1, dtype=long)
            drafts, accepted = rand(9999, cap, 3, dtype=long), rand(4, cap)
            drafts[slot, 2] = -1 if blocks == 1 else 7
            done[slot] = n
            src = [rand(60000, cap, 4) for _ in range(4)]
            source, row = rand(60000, cap, pages), rand(60000, pages)
            old = row.clone()
            out = lambda *shape, dtype=torch.int32: torch.full(shape, 77, dtype=dtype)
            ids, pos, slots = out(4), out(4, dtype=long), out(5, stride, dtype=long)
            lengths, starts, spec_starts = out(1), out(2), out(2)
            padding, masks = torch.ones(4, dtype=torch.bool), torch.zeros(1).bool()
            rows, states = [[out(4) for _ in range(4)] for _ in range(2)]
            index = [out(4, dtype=long), out(4, 1), out(1), out(4), out(4), out(4)]
            taken, tokens = out(1), out(4)
            fine_row, fine_rows = out(wide), out(4, wide)
            counts = out(1, dtype=long)
            tensors = [done, last, drafts, accepted, ids, pos, lengths, starts, padding]
            tensors += [slots, *src, *rows, *states, taken, masks, spec_starts, tokens]
            tensors += [source, row, fine_row, fine_rows, *index, counts]
            cw.stage(layout, tensors, slot, prompt, blocks)

            at = torch.arange(n, n + 4)
            table = torch.where(torch.arange(pages) < blocks, source[slot], old)
            names = (table[:, None] * spread + torch.arange(split)).flatten()
            assert ids.tolist() == [last[slot, 0].item(), *drafts[slot].tolist()]
            assert torch.equal(pos, at) and lengths.item() == n + 4
            assert starts.tolist() == spec_starts.tolist() == [0, 4]
            assert not padding.any() and masks.all()
            assert counts.item() == (drafts[slot] != -1).sum()
            assert taken.item() == accepted[slot] and tokens.tolist() == [0, 1, 2, 3]
            for g in range(4):
                assert torch.equal(rows[g], src[g][slot])
                assert torch.equal(states[g], src[g][slot])
                assert torch.equal(slots[g, :4], src[g][slot, 0].long() * state + at)
            assert torch.equal(row, table) and torch.equal(fine_row, names)
            assert (fine_rows == names).all()
            where = source[slot][at // page].long() * page + at % page
            assert torch.equal(slots[4, :4], where) and (slots[:, 4:] == 77).all()
            keys = names[at // fine].long() * fine + at % fine
            assert torch.equal(index[0], keys)
            assert index[1].flatten().tolist() == (at + 1).tolist()
            assert index[2].item() == 4 and index[3].tolist() == [1] * 4
            assert index[4].tolist() == index[5].tolist() == [0] * 4

            for request in (slot, -1):
                one = [out(1, dtype=long), out(wide), out(1, wide), out(1, dtype=long)]
                one += [out(1, 1), out(1), out(1), out(1), torch.tensor(0)]
                state_in = torch.tensor([request, -1]), at[1:2].clone(), lengths
                cw.draft_step(layout, [*state_in, source, row, *one], 2)
                real = request >= 0
                assert one[0].item() == (where[1].item() if real else -1)
                assert one[3].item() == (keys[1].item() if real else -1)
                assert torch.equal(one[1], names) and torch.equal(one[2][0], names)
                assert [t.item() for t in one[4:]] == [n + 4, 1, 1, 0, 2]
    print("PASS c1 staging and draft step, TP1 and TP2 layouts, page edges, padding")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    os.environ.update(VLLM_TARGET_DEVICE="cpu")
    check()
