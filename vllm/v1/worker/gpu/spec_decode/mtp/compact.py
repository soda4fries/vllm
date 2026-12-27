# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compact BF16 MTP3 proposals for the balanced ML5 TP2 draft head."""

from importlib.metadata import version

import torch
from packaging.version import Version

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    _gumbel_combine_kernel,
    gumbel_noised_argmax,
    spec_step_seed,
)
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache


@triton.jit
def _propose(
    x,
    ids,
    mapping,
    temperature,
    seeds,
    positions,
    step,
    cache,
    winners,
    maxima,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    req = tl.load(mapping + row)
    col = tl.load(step)
    off = tile * BLOCK + tl.arange(0, BLOCK)
    logits = tl.load(x + row * 65536 + off)
    tl.store(
        cache + (req * 3 + col) * 65536 + off, logits, mask=(off >= 0) & (req >= 0)
    )
    temp = tl.load(temperature + req, mask=req >= 0, other=0.0)
    seed = tl.load(seeds + req, mask=req >= 0, other=0)
    value, idx = gumbel_noised_argmax(
        logits.to(tl.float32),
        tl.load(ids + off),
        off >= 0,
        spec_step_seed(seed, col),
        tl.load(positions + row),
        temp,
        IS_DRAFTING=True,
        USE_FP64=False,
    )
    dest = row * (65536 // BLOCK) + tile
    tl.store(winners + dest, tl.load(ids + tile * BLOCK + idx))
    tl.store(maxima + dest, value)


class CompactDraftCache(DraftLogitsCache):
    @classmethod
    def for_mtp(cls, speculator, backend: str):
        cfg = speculator.vllm_config
        if not (
            cfg.additional_config.get("gfx1201_draft_vocab")
            and cfg.parallel_config.tensor_parallel_size == 2
            and cfg.parallel_config.prefill_context_parallel_size == 1
            and speculator.num_speculative_steps == 3
            and speculator.vocab_size == 262144
            and speculator.speculative_config.rejection_sample_method == "standard"
            and not speculator.use_fp64_gumbel
            and not speculator.use_acceptance_estimator
            and speculator.draft_watermarker is None
            and speculator.model.logits_processor.head_dtype == torch.bfloat16
        ):
            raise ValueError(
                "Expected ML5 TP2 probabilistic BF16 MTP3 with standard rejection"
            )
        return cls(speculator.max_num_reqs, speculator.model.draft_vocab_ids, backend)

    def __init__(self, rows: int, ids: torch.Tensor, backend: str):
        if backend not in ("fly", "triton") or ids.shape != (65536,):
            raise ValueError("Expected fly or triton and the balanced 65536 draft map")
        if backend == "fly" and Version(version("flydsl")) < Version("0.4.1"):
            raise RuntimeError("RDNA requires FlyDSL >= 0.4.1")
        # The head loader already checked the map digest, order and uniqueness.
        super().__init__(
            rows,
            3,
            ids.numel(),
            dtype=torch.bfloat16,
            fill=-torch.inf,
            device=ids.device,
        )
        self.backend = backend
        self.ids = ids.int().contiguous()
        self.target_to_draft = ids.new_full((262144,), -1, dtype=torch.int32)
        self.target_to_draft.scatter_(
            0, ids, torch.arange(ids.numel(), device=ids.device, dtype=torch.int32)
        )

    def sample(self, x, mapping, temperature, seeds, positions, step):
        rows = x.shape[0]
        assert x.dtype == torch.bfloat16 and x.shape == (rows, 65536)
        assert temperature.dtype == torch.float32 and step.numel() == 1
        assert all(t.dtype == torch.int64 for t in (mapping, seeds, positions, step))
        # Each tile writes a target ID. Sorted columns preserve the tie order.
        block = 256
        tiles = 65536 // block
        winners = x.new_empty((rows, tiles), dtype=torch.int32)
        maxima = x.new_empty((rows, tiles), dtype=torch.float32)
        args = (
            x.contiguous(),
            self.ids,
            mapping.contiguous(),
            temperature,
            seeds,
            positions.contiguous(),
            step,
            self.values,
            winners,
            maxima,
        )
        if self.backend == "fly":
            from .compact_fly import launch

            launch(*args)
        else:
            _propose[(rows, tiles)](*args, BLOCK=block, num_warps=2)
        result = x.new_empty(rows, dtype=torch.int64)
        _gumbel_combine_kernel[(rows,)](
            winners,
            tiles,
            maxima,
            tiles,
            result,
            tiles,
            PADDED_NUM_BLOCKS=tiles,
            num_warps=1,
        )
        return result
