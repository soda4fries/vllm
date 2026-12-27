# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the gfx1201 TP2 greedy head."""

import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

from vllm import envs
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    _mxfp8_e4m3_quantize_torch,
    dequant_mxfp8_to_bf16,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.models.mistral.mistral_large5.amd import gfx1201_certified as ch
from vllm.v1.worker.gpu.sample.sampler import Sampler

RANK = "vllm.distributed.parallel_state.get_tensor_model_parallel_rank"


class Certificate(unittest.TestCase):
    def test_bounds(self):
        gen = torch.Generator().manual_seed(97)
        w = torch.randn(256, ch.K, generator=gen).bfloat16()
        w[5].zero_()
        x = torch.randn(4, ch.K, generator=gen).bfloat16().double()
        q, s = _mxfp8_e4m3_quantize_torch(w)
        for b, sc in ((w, None), (q, s)):
            exact = b if sc is None else dequant_mxfp8_to_bf16(b, sc)
            proxy = ch.build_proxy(b, sc, 37)
            codes, plane, step, radius = proxy
            p = (
                torch.stack((codes & 15, codes >> 4), -1)
                .double()
                .reshape(len(w), -1, 32)
            )
            p += ((plane[:, :, None] >> torch.arange(32)) & 1) * 16 - 16
            p = (p.reshape(len(w), -1, 32) * step.double().unsqueeze(-1)).flatten(1)
            err = ((exact.double() - p) @ x.T).abs()
            self.assertTrue((err <= radius[:, None] * x.norm(dim=1)).all())
            self.assertEqual(radius[5], 0)
            before = tuple(t.data_ptr() for t in proxy)
            ch.build_proxy(w.flip(0), out=proxy)
            self.assertEqual(before, tuple(t.data_ptr() for t in proxy))
            self.assertEqual(radius[-6], 0)

    def test_tp2_ties_and_row_invariance(self):
        gen = torch.Generator().manual_seed(19)
        w = torch.randn(2, 256, ch.K, generator=gen).bfloat16()
        w[1, 255] = w[0, 17] = w[0, 3]
        x = torch.stack([w[0, 3], w[1, 77], -w[0, 31], torch.zeros_like(w[0, 3])])
        shards = []
        for shard in w:
            codes, plane, step, radius = ch.build_proxy(shard)
            q = torch.stack((codes & 15, codes >> 4), -1).int().view(len(shard), -1, 32)
            q += ((plane[:, :, None] >> torch.arange(32)) & 1) * 16 - 16
            p = (q * step.float()[:, :, None]).flatten(1)
            a = x.float() @ p.T
            exact = (x.double() @ shard.double().T).float()
            seed = exact.gather(1, a.argmax(-1, keepdim=True))
            possible = a + x.float().norm(dim=1, keepdim=True) * radius >= seed
            self.assertTrue((possible | (exact < exact.amax(-1, keepdim=True))).all())
            shards.append((possible, exact))
        dense = torch.cat([s[1] for s in shards], dim=1)
        self.assertEqual(dense[0].argmax(), 3)
        self.assertEqual(dense[1].argmax(), 256 + 77)
        for m in range(1, 5):
            scores = []
            for possible, exact in shards:
                tiles = possible[:m].reshape(m, -1, 16).any(0).any(1)
                scores.append(
                    exact[:m].masked_fill(~tiles.repeat_interleave(16), -torch.inf)
                )
            sparse = torch.cat(scores, dim=1)
            self.assertTrue(torch.equal(sparse.argmax(-1), dense[:m].argmax(-1)))
            self.assertTrue(torch.equal(sparse.amax(-1), dense[:m].amax(-1)))
            self.assertEqual(sparse[0, 3], sparse[0, 511])
            if m == 4:
                self.assertTrue(torch.isfinite(sparse).all())

    def test_domain(self):
        for bad in (torch.inf, torch.nan, 2**33, 2.0**-49, 2.0**-132):
            with self.assertRaises(ValueError):
                ch.build_proxy(torch.full((1, 32), bad, dtype=torch.bfloat16))

    def test_eligibility_and_dispatch(self):
        sampler = object.__new__(Sampler)
        temp = np.array([0.0, 1.0])
        sampler.sampling_states = NS(temperature=NS(np=temp))
        sampler.needs_logits_processing = np.zeros(2, dtype=bool)
        sampler.get_logprobs_dims = lambda idx: None
        sampler.trace_replay_state = None
        sampler.return_sampling_mask = False
        runner = NS(
            sampler=sampler,
            masked_token_ids=None,
            lora_config=None,
            prompt_logprobs_worker=NS(uses_prompt_logprobs=np.zeros(2, dtype=bool)),
            structured_outputs_worker=NS(mask_stride=4),
        )
        batch = NS(
            idx_mapping_np=np.array([0]),
            has_structured_output_reqs=False,
            logits_indices=torch.arange(3),
            req_ids=["a"],
        )
        runner.model_state = NS(compute_sample_logits=lambda x: ch._GREEDY.get())

        def run(grammar=None):
            result = ch.sample_logits(runner, batch, grammar, torch.empty(0))
            self.assertFalse(ch._GREEDY.get())
            return result

        self.assertTrue(run())
        bits = np.arange(4 * 2 * ch.N // 32, dtype=np.int32).reshape(4, -1)
        mask = NS(structured_output_request_ids=["a"], grammar_bitmask=bits)
        for rank, half in enumerate(np.split(bits[:3], 2, axis=1)):
            with (
                patch(RANK, return_value=rank),
                patch.object(batch, "has_structured_output_reqs", True),
            ):
                self.assertTrue(np.array_equal(run(mask).allowed.cpu(), half))
        for name, value in [
            ("structured_output_request_ids", ["b"]),
            ("grammar_bitmask", bits[:3]),
        ]:
            with patch.object(mask, name, value):
                self.assertFalse(run(mask), name)
        for target, name, value in [
            (runner, "masked_token_ids", [1]),
            (runner, "lora_config", True),
            (batch, "has_structured_output_reqs", True),
            (batch, "idx_mapping_np", np.array([0, 1])),
            (sampler, "trace_replay_state", object()),
            (sampler, "return_sampling_mask", True),
            (sampler, "needs_logits_processing", np.ones(2, dtype=bool)),
            (sampler, "get_logprobs_dims", lambda idx: (1, 0)),
            (
                runner.prompt_logprobs_worker,
                "uses_prompt_logprobs",
                np.ones(2, dtype=bool),
            ),
        ]:
            with patch.object(target, name, value):
                self.assertFalse(run(), name)
        head = object.__new__(ch.CertifiedHead)
        head.w = torch.empty(0)
        layer = NS(
            _gfx1201_certified=head,
            quant_method=object.__new__(UnquantizedEmbeddingMethod),
            weight=torch.zeros(1, ch.K, dtype=torch.bfloat16),
        )
        processor = NS(
            scale=1.0, soft_cap=None, org_vocab_size=2 * ch.N, head_dtype=torch.float32
        )
        runner.model_state.compute_sample_logits = lambda x: (
            LogitsProcessor._apply_head(processor, layer, x, None)
        )
        x = torch.zeros(5, ch.K, dtype=torch.bfloat16)
        with (
            patch.object(
                ch.CertifiedHead,
                "__call__",
                lambda self, x, allowed: torch.ones(len(x), ch.N),
            ),
            patch(
                "vllm.model_executor.kernels.linear.mxfp8.rdna._use_decode_wmma",
                return_value=True,
            ),
        ):
            for m in range(1, 6):
                out = ch.sample_logits(runner, batch, None, x[:m])
                self.assertEqual(out.flatten()[0], 1 if m <= 4 else 0)
            self.assertEqual(runner.model_state.compute_sample_logits(x[:1]).item(), 0)
            for name, value in [
                ("scale", 2.0),
                ("soft_cap", 1.0),
                ("org_vocab_size", 2 * ch.N - 1),
            ]:
                with patch.object(processor, name, value):
                    self.assertEqual(
                        ch.sample_logits(runner, batch, None, x[:1]).item(), 0
                    )
        runner.model_state.compute_sample_logits = lambda x: 1 / 0
        with self.assertRaises(ZeroDivisionError):
            run()
        self.assertFalse(ch._GREEDY.get())

    def test_default_off(self):
        name = "VLLM_ROCM_GFX1201_CERTIFIED_HEAD"
        with patch.dict(os.environ):
            os.environ.pop(name, None)
            self.assertEqual(envs.environment_variables[name](), "off")
            for key in ("triton", "flydsl"):
                os.environ[name] = key
                self.assertEqual(envs.environment_variables[name](), key)


if __name__ == "__main__":
    unittest.main()
