# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU check of the certified head at the target-graph / sampler boundary."""

import os
import site
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HEAD = "VLLM_ROCM_ML5_GFX950_CERTIFIED_HEAD"
TP2 = "VLLM_ROCM_ML5_TP2_ASSIST"


def check():
    sys.path.insert(0, str(ROOT))
    import torch

    import vllm

    assert torch.version.cuda is torch.version.hip is None
    assert Path(vllm.__file__).is_relative_to(ROOT)
    vllm.__path__.append(str(Path(site.getsitepackages()[0]) / "vllm"))
    from vllm import envs
    from vllm.models.mistral.mistral_large5.amd import gfx950_attn_region as region
    from vllm.models.mistral.mistral_large5.amd import gfx950_certified_head as ch
    from vllm.models.mistral.mistral_large5.amd.model import MistralLarge5ForCausalLM
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    os.environ.pop(HEAD, None)
    envs.disable_envs_cache()
    assert getattr(envs, HEAD) == "off"
    assert "VLLM_ROCM_ML5_GFX950_DRAFT_VOCAB" not in envs.environment_variables
    os.environ.update(
        VLLM_ROCM_ML5_MI_REGION_ATTN="1", VLLM_ROCM_ML5_PIN_INDUCTOR_CONFIGS="1"
    )
    assert region.envs.VLLM_ROCM_ML5_MI_REGION_ATTN
    layer = object.__new__(ch.ParallelLMHead)
    torch.nn.Module.__init__(layer)
    layer.tp_size, layer.tp_rank = 1, 0
    layer.quant_method = ch.UnquantizedEmbeddingMethod()
    layer.weight = NS(
        shape=(ch.V, ch.K),
        is_contiguous=lambda: True,
        is_cuda=True,
        data=object(),
        data_ptr=lambda: 123,
        dtype=torch.bfloat16,
    )
    with patch(
        "vllm.model_executor.layers.logits_processor.get_current_vllm_config",
        return_value=NS(model_config=NS(head_dtype=torch.float32)),
    ):
        proc = ch.LogitsProcessor(ch.V)
    model = NS(lm_head=layer, logits_processor=proc)
    # Only the allocation, capture and GPU computation are simulated.
    head = object.__new__(ch.CertifiedHead)
    head.ready, head.address, head.proxy, head.turn = True, 123, (), 0
    head.words, head.rank = slice(None), None
    head.slots = [
        NS(np=np.zeros((4, ch.V // 32), dtype=np.int32)) for _ in range(ch.SLOTS)
    ]
    head.rows = torch.zeros(4, ch.K, dtype=torch.bfloat16)
    head.out = torch.zeros(4, ch.V)
    calls = []
    head.graphs = {
        (m, slot): NS(replay=lambda m=m, slot=slot: calls.append((m, slot)))
        for m in range(1, 5)
        for slot in range(ch.SLOTS + 1)
    }
    load = MistralLarge5ForCausalLM.process_weights_after_loading
    with (
        patch.object(ch, "GFX950", True),
        patch.object(ch, "CertifiedHead", return_value=head) as build,
    ):
        load(model)
        assert not hasattr(model, "certified_head")
        os.environ[HEAD] = "flydsl"
        layer.tp_size, layer.tp_rank = 2, 1
        layer.weight.shape = (ch.V // 2, ch.K)
        load(model)
        build.assert_not_called()
        os.environ[TP2] = "1"
        load(model)
        build.assert_called_once_with(layer.weight.data, "flydsl", 1)
        os.environ.pop(TP2)
        build.reset_mock()
        del model.certified_head
        layer.tp_size, layer.tp_rank = 1, 0
        layer.weight.shape = (ch.V, ch.K)
        load(model)
        build.assert_called_once_with(layer.weight.data, "flydsl", None)
        assert model.certified_head is head

    sampler = object.__new__(Sampler)
    sampler.return_sampling_mask = False
    sampler.trace_replay_state = None
    sampler.get_logprobs_dims = Mock(return_value=None)
    sampler.sampling_states = NS(temperature=NS(np=np.zeros(1)))
    sampler.needs_logits_processing = np.zeros(1, dtype=bool)
    mask = Mock()
    compute = Mock(return_value=torch.zeros(32, 8))
    runner = NS(
        model=NS(language_model=model),
        sampler=sampler,
        speculator=NS(draft_logits=None),
        draft_early_exit=None,
        speculative_config=NS(
            rejection_sample_method="standard", enable_adaptive_verification=False
        ),
        rejection_sampler=object.__new__(RejectionSampler),
        prompt_logprobs_worker=NS(
            token_id_scores={}, uses_prompt_logprobs=np.zeros(1, dtype=bool)
        ),
        structured_outputs_worker=NS(mask_stride=4, apply_grammar_bitmask=mask),
        lora_config=None,
        batch_sharder=None,
        masked_token_ids=None,
        model_state=NS(
            select_sample_hidden_states=lambda x, b: x[b.logits_indices],
            compute_sample_logits=compute,
        ),
    )
    x = torch.arange(32 * ch.K, dtype=torch.bfloat16).view(32, ch.K)
    before = x.clone()
    result = NS(num_sampled=1, num_rejected=0)

    def step(m, *, certified=True, grammar=False, mismatch=False):
        n = len(calls)
        compute.reset_mock()
        mask.reset_mock()
        indices = torch.arange(31, 31 - m, -1)
        batch = NS(
            logits_indices=indices,
            idx_mapping_np=np.array([0]),
            req_ids=["q"],
            num_reqs=1,
            num_draft_tokens=m - 1,
            has_structured_output_reqs=grammar,
        )
        output = None
        if grammar:
            output = NS(
                structured_output_request_ids=["other" if mismatch else "q"],
                grammar_bitmask=np.full((4, ch.V // 32), n, dtype=np.int32),
            )
        prev = head.turn
        GPUModelRunner.sample(runner, x, batch, output)
        assert len(calls) == n + int(certified)
        assert compute.call_count == int(not certified)
        assert mask.call_count == int(grammar)
        if certified:
            slot = (prev + 1) % ch.SLOTS if grammar else ch.SLOTS
            assert calls[-1] == (m, slot)
            assert torch.equal(head.rows[:m], x[indices])
            if grammar:
                assert np.array_equal(
                    head.slots[slot].np[:m], output.grammar_bitmask[:m, head.words]
                )
        assert torch.equal(x, before)

    with (
        patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ) as capturing,
        patch.object(Sampler, "__call__", return_value=result),
        patch.object(RejectionSampler, "__call__", return_value=result),
    ):
        for m in (1, 2, 3, 4, 1, 4):
            step(m)
            step(m, grammar=True)
        for m in (5, 8, 16, 32):
            step(m, certified=False)
        step(4, grammar=True, mismatch=True, certified=False)
        capturing.return_value = True
        step(4, certified=False)
        capturing.return_value = False
        sampler.get_logprobs_dims.return_value = (1, 1)
        step(4, certified=False)
        sampler.get_logprobs_dims.return_value = None
        # A TP2 rank reads its half of the grammar.
        half = ch.V // 64
        head.words, head.rank = slice(half, 2 * half), 1
        head.slots = [NS(np=np.zeros((4, half), dtype=np.int32)) for _ in head.slots]
        for m in range(1, 5):
            step(m)
            step(m, grammar=True)
        # A fault on either rank stops both.
        head.valid = torch.zeros(1)
        for mine, both in ((None, [1, 0]), (ValueError("mine"), [0, 1])):
            with patch.object(
                ch, "tensor_model_parallel_all_gather", return_value=torch.tensor(both)
            ):
                try:
                    head._agree(mine)
                except ValueError as e:
                    assert mine is None or e is mine
                else:
                    raise AssertionError
        # Running out of memory on one rank is a fault of both, and the head stays off.
        with (
            patch.object(ch, "build_proxy", side_effect=RuntimeError("out of memory")),
            patch.object(
                ch, "tensor_model_parallel_all_gather", return_value=torch.zeros(1)
            ) as agree,
        ):
            try:
                head.refresh(None)
            except ValueError as e:
                assert agree.called and not head.ready and "out of memory" in str(e)
            else:
                raise AssertionError
        head.ready = True
        os.environ[HEAD] = "off"
        step(4, certified=False)
    print("PASS TP1 and TP2, M1-4 greedy and grammar slots, unchanged hidden rows")
    print(
        "PASS off, TP2, M5/8/16/32, mismatched grammar, capture and logprob fallbacks"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    check()
