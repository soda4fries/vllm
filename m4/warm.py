# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In-process late16 shape coverage after loading, outside capture and serving."""

import json
import time

import torch


def shapes(cfg):
    limit = cfg.scheduler_config.max_num_batched_tokens
    sampled = cfg.scheduler_config.max_num_seqs * (1 + cfg.num_speculative_tokens)
    if sampled > 48 or limit < sampled:
        raise ValueError("Requires the TP2 decode profile with at most 48 logits")
    # Eager skinny GEMM and captured WMMA use different launchers at small M.
    for m in range(1, sampled + 1):
        yield m, True, True
        yield m, False, True
    for m in range(1, limit + 1):
        yield m, False, False


@torch.inference_mode()
def prime(lm, cfg, path):
    from vllm.model_executor.kernels.linear.mxfp8 import rdna_mx8_exact as mx

    gdp = lm.model.layers[16].self_attn.wqkv_gate
    limit = cfg.scheduler_config.max_num_batched_tokens
    x = torch.ones((limit, 3072), device=gdp.weight.device, dtype=torch.bfloat16)
    calls = list(shapes(cfg))
    stats = []
    builders = (mx._build_wmma_1201, mx._build_wide_1201)
    for sweep in range(2):
        before = [b.cache_info().misses for b in builders]
        start = time.monotonic()
        host = []
        for i, (m, head, decode) in enumerate(calls):
            layer = lm.lm_head if head else gdp
            t = time.monotonic_ns()
            y = mx.rdna_mx8_linear(
                x[:m], layer.weight, layer.weight_scale, head=head, decode_graph=decode
            )
            if y is None or y.shape != (m, 131072 if head else 9216):
                raise RuntimeError(f"Missing exact packed launcher for {m=} {head=}")
            del y
            host.append((time.monotonic_ns() - t) / 1e6)
            if i % 64 == 63:
                torch.accelerator.synchronize()
                with path.with_suffix(".progress").open("a") as log:
                    print(sweep, i + 1, m, time.monotonic() - start, file=log)
        torch.accelerator.synchronize()
        misses = [
            b.cache_info().misses - n for b, n in zip(builders, before, strict=True)
        ]
        stats.append(
            dict(seconds=time.monotonic() - start, host_ms=host, misses=misses)
        )
        if sweep and any(misses):
            raise RuntimeError(f"Repeated FlyDSL specialization {misses}")
        if any(
            getattr(
                mx._build_wide_1201(m, 9216, 3072, False, 64, 4, True).args[0],
                "_cf",
                None,
            )
            is None
            for m in range(49, limit + 1)
        ):
            raise RuntimeError("Incomplete GDP warmup")
    path.write_text(json.dumps(dict(calls=calls, sweeps=stats)))
