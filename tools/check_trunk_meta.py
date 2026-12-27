# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check TP1 MTP3 replay metadata for every possible draft mask on CPU."""

import os
import site
import sys
from pathlib import Path
from types import SimpleNamespace as NS

os.environ.update(
    TRITON_INTERPRET="1",
    VLLM_TARGET_DEVICE="cpu",
    CUDA_VISIBLE_DEVICES="",
    HIP_VISIBLE_DEVICES="",
    ROCR_VISIBLE_DEVICES="",
)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def check_consensus():
    from contextlib import nullcontext
    from unittest.mock import Mock, patch

    import torch

    from vllm.v1.worker.gpu.spec_decode.mtp.consensus_skip import (
        SkipConsensusMTPSpeculator,
    )
    from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator
    from vllm.v1.worker.gpu.spec_decode.mtp.suffix_speculator import mtp_suffix_assist

    # Run the actual Triton matcher. Substitute only the event and draft model.
    suffix = list(range(8))
    answer = [51, 52, 53]
    fallback = torch.tensor([[21, 22, 23]])
    for second, temperature, sampled, hit in (
        (answer, 0.0, 1, True),
        ([51, 52, 54], 0.0, 1, False),
        (answer, 1.0, 1, False),
        (answer, 0.0, 0, False),
    ):
        tokens = torch.tensor(
            [suffix + answer + suffix + second + suffix], dtype=torch.int32
        )
        length = torch.tensor([tokens.size(1)], dtype=torch.int32)
        index = torch.tensor([0])
        temp = torch.tensor([temperature])
        counts = torch.tensor([sampled], dtype=torch.int32)
        expected = fallback.clone()
        mtp_suffix_assist(expected, tokens, length, index, temp, counts, consensus=True)
        assert torch.equal(expected, torch.tensor([answer]) if hit else fallback)
        obj = object.__new__(SkipConsensusMTPSpeculator)
        obj._eligible = True
        obj._pending = False
        obj._tail = None
        obj._proposal = torch.empty_like(fallback)
        obj._host = torch.empty(1, dtype=torch.int64)
        obj._ready = Mock()
        obj.target_temperature = temp
        obj.draft_tokens = fallback.clone()
        obj.req_states = NS(
            all_token_ids=NS(gpu=tokens),
            total_len=NS(gpu=length),
            draft_tokens=torch.empty_like(fallback),
        )
        batch = NS(
            num_reqs=1,
            has_structured_output_reqs=False,
            decode_graph_eligible=True,
            num_tokens=4,
            idx_mapping=index,
            seq_lens=length,
        )
        with (
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(
                MTPSpeculator,
                "propose",
                side_effect=lambda self, b, **kw: self._run_multi_step_decode(b, None),
            ),
            patch.object(MTPSpeculator, "_run_multi_step_decode") as decode,
        ):
            proposed = obj.propose(batch, num_sampled=counts)
            obj.req_states.draft_tokens[index] = proposed
            obj.resolve_consensus(nullcontext)
            assert obj._tail is None and not obj._pending
            assert decode.call_count == int(not hit)
            assert torch.equal(obj.req_states.draft_tokens, expected)
    print("A7 consensus and shortcut match on hit, mismatch, sampled and empty rows")


def main():
    import torch

    import vllm

    vllm.__path__.append(str(Path(site.getsitepackages()[0]) / "vllm"))
    from vllm.models.mistral.mistral_large5.amd.gfx950_c1_meta import Metadata
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    if not __debug__:
        raise RuntimeError("This test needs Python assertions")
    assert torch.version.cuda is None and torch.version.hip is None
    check_consensus()
    accepted = torch.tensor([3, 1, 4, 2], dtype=torch.int32)
    drafts = torch.full((4, 3), -1, dtype=torch.int64)
    runner = NS(
        device="cpu",
        speculator=object(),
        req_states=NS(draft_tokens=drafts),
        draft_early_exit=None,
        model_state=NS(
            take_draft_counts=lambda batch: None, num_new_sampled_tokens_per_step=1
        ),
    )
    meta = Metadata(runner, "triton")
    count = GPUModelRunner._get_num_drafted_and_verified
    for i in range(4):
        slot = torch.tensor([i], dtype=torch.int64)
        batch = NS(
            idx_mapping=slot,
            cu_num_logits=torch.tensor([0, 4]),
            num_draft_tokens_per_req=[3],
        )
        for bits in range(8):
            drafts[i] = torch.tensor([j if bits & (1 << j) else -1 for j in range(3)])
            runner._c1_meta = None
            expected = count(runner, batch)
            records = torch.arange(16, dtype=torch.int32).reshape(4, 4) + bits
            outputs = torch.full_like(records, -1)
            counters = torch.tensor([-1], dtype=torch.int64)
            dest = torch.full_like(accepted[:1], -1)
            mask = torch.zeros(1, dtype=torch.int8)
            starts = torch.full_like(accepted[:2], -1)
            rows = torch.full_like(accepted, -1)
            tokens = torch.full_like(rows, -1)
            meta.run(
                (
                    slot,
                    counters,
                    accepted,
                    drafts.view(-1),
                    *records,
                    *outputs,
                    dest,
                    mask,
                    starts,
                    rows,
                    tokens,
                )
            )
            assert torch.equal(outputs, records) and dest.item() == accepted[i].item()
            assert mask.item() == 1 and starts.tolist() == [0, 4]
            assert rows.tolist() == list(range(4)) and tokens.tolist() == [0] * 4
            runner._c1_meta = meta
            meta.pending = batch, counters
            assert meta.take(object()) is None
            actual = count(runner, batch)
            assert all(torch.equal(x, y) for x, y in zip(expected, actual))
            assert counters.item() == bits.bit_count() and meta.take(batch) is None
    print("A7 metadata and counts match for 4 slots x 8 draft masks")


if __name__ == "__main__":
    main()
