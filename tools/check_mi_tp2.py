# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of gfx950 TP2 prefill warm-up and MQA ahead input contracts."""

import os
import site
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch


def check_warmup():
    from vllm.models.mistral.mistral_large5.amd import gfx950_mx8_warmup as mx8
    from vllm.v1.worker.gpu import warmup as w

    cfg = NS(
        kernel_config=NS(enable_jit_warmup=True),
        speculative_config=NS(method="mtp"),
        num_scheduled_spec_tokens=3,
        parallel_config=NS(world_size_across_dp=2, tensor_parallel_size=2, rank=1),
        cache_config=NS(cache_dtype="bfloat16"),
    )
    runner = NS(
        device="meta",
        vllm_config=cfg,
        model_config=NS(quantization="mistral_large5"),
        max_num_reqs=16,
        decode_query_len=4,
    )

    def record(tp, enabled):
        cfg.parallel_config.world_size_across_dp = (
            cfg.parallel_config.tensor_parallel_size
        ) = tp
        with (
            patch.object(w.current_platform, "is_rocm", return_value=True),
            patch.object(w.current_platform, "is_device_capability", return_value=True),
            patch.object(w.envs, "VLLM_ROCM_ML5_TP2_PREFILL_WARMUP", enabled),
            patch.object(w.envs, "VLLM_ROCM_ML5_TP1_PREFILL_WARMUP", False),
            patch.object(mx8, "warmup_mx8_prefill") as probe,
            patch.object(w, "_warmup_bf16_sparse_mqa"),
            patch.object(w, "run_context_prefill_warmup", return_value=True) as context,
            patch.object(
                w, "run_mixed_prefill_decode_warmup", return_value=True
            ) as mixed,
        ):
            w._warmup_mistral_mtp(runner, None, None)
            if tp == 2 and enabled:
                probe.assert_called_once_with("meta", 2, 1)
            else:
                probe.assert_not_called()
            return (
                [
                    (c.kwargs["num_decode_reqs"], c.args[3])
                    for c in mixed.call_args_list
                ],
                [(c.args[3], c.kwargs["query_len"]) for c in context.call_args_list],
            )

    assert record(1, False) == record(1, True)
    base, ctx = record(2, False)
    assert len(base) == 5 and not ctx
    prompts, ctx = record(2, True)
    lengths = [3060, 6400, 6660, 8191, 8192, 10760, 12288, 12296, 16264]
    assert prompts == base + [(0, n) for n in lengths]
    assert ctx == [(2048, 8), (16128, 257), (16128, 2048)]
    print("PASS TP2 nine single prompts and three context chunks, TP1 unchanged")


def check_ahead():
    import torch

    from vllm.models.mistral.mistral_large5.amd import gfx950_mqa_ahead as ahead

    q = torch.empty(4, 8, 256, dtype=torch.bfloat16)
    cache = q.new_empty(384, 512)
    indices = torch.full((4, 2048), -1, dtype=torch.int32)
    table = torch.zeros(4, 1, dtype=torch.int32)
    requests = torch.arange(4, dtype=torch.int32)

    def call(rows=cache, **opts):
        ahead.sparse_mqa_ahead(
            q, rows, 384, 384, indices, table, requests, 1 / 16, q, **opts
        )

    # Stop immediately before the first GPU pointer is acquired.
    class Ready(Exception):
        pass

    def expect(error, *args, **opts):
        try:
            call(*args, **opts)
        except error:
            return
        raise AssertionError(f"expected {error}")

    with patch.object(ahead, "zero_row", side_effect=Ready):
        indices[:, :180] = torch.arange(180)
        expect(Ready)
        for at in (0, 31, 32, 100, 127, 128, 178):
            for invalid in (-1, 384):
                indices[2, at] = invalid
                expect(RuntimeError)
                indices[2, at] = at
        with patch.object(torch, "_assert_async", side_effect=AssertionError):
            expect(Ready, prefix_guaranteed=True)
        for bad in (cache.float(), cache[:, :256], cache[::2]):
            expect(AssertionError, bad)
        with patch.object(ahead, "SPLITS", 8):
            expect(AssertionError)
    print("PASS MQA prefix, interior holes, table bounds, BF16 cache stride, 16 splits")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    os.environ.update(
        COMPILE_ONLY="1", FLYDSL_GPU_ARCH="gfx950", VLLM_TARGET_DEVICE="cpu"
    )
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch

    import vllm

    assert torch.version.cuda is torch.version.hip is None
    vllm.__path__.append(str(Path(site.getsitepackages()[0]) / "vllm"))
    check_warmup()
    check_ahead()
