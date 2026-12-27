# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""R9700 Mixed CPU coverage for tools/check_trunk.py. No device launches."""

import sys
from collections import defaultdict
from types import SimpleNamespace as NS
from unittest.mock import patch


def check_mx4_warmup(net, packed):
    """Audit full TP2 shapes with launch spies and compare small CPU projections."""
    import torch

    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        dequantize_mxfp4_e8m0,
    )
    from vllm.models.mistral.mistral_large5.amd.dense_policy import HEAD
    from vllm.models.mistral.mistral_large5.amd.mlp import clamped_relu2

    decode, eager, budget = packed.warmup_rows
    shards = {}
    for name in packed.expected:
        path = name.removeprefix("language_model.")
        layer = net.get_submodule(path)
        n, k = packed.shard(name)
        layer.quant_method.processed = True
        if name == HEAD:
            layer.quant_method.draft_source = object()
            w = torch.empty(n, k, device="meta", dtype=torch.float8_e4m3fn)
            s = torch.empty(n, k // 32, device="meta", dtype=torch.uint8)
        else:
            if n not in shards:
                w = torch.arange(256, dtype=torch.uint8).repeat(n, k // 512)
                s = torch.full((n, k // 32), 125, dtype=torch.uint8)
                shards[n] = w, s
            w, s = shards[n]
            if name.endswith(".w1"):
                net.get_submodule(path.rpartition(".")[0]).clamp_scale = 16.0
        layer.weight = torch.nn.Parameter(w, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(s, requires_grad=False)

    def project():
        # Exercise real E2M1 unpack, scale expansion and W1 activation on
        # deterministic slices. The CPU comparison does not emulate WMMA.
        for n, (w, s) in shards.items():
            b = dequantize_mxfp4_e8m0(w[:32, :32], s[:32, :2], torch.bfloat16)
            x = (torch.arange(decode * 64).reshape(decode, 64) % 13 - 6).bfloat16()
            for m in range(1, decode + 1):
                y = x[:m] @ b.T
                if n == 6144:
                    y = clamped_relu2(y, 16.0)
                yield y.view(torch.uint8).numpy().tobytes()

    calls = defaultdict(list)

    def launch(x, w, s, *, decode_graph, relu2=False, clamp=16.0):
        m, k = x.shape
        n = w.shape[0]
        assert not torch.is_grad_enabled()
        assert x.dtype == torch.bfloat16 and not x.count_nonzero()
        assert w.shape[1] * 2 == k and s.shape == (n, k // 32)
        assert relu2 == (n == 6144) and clamp == 16.0
        calls[n, decode_graph].append(m)
        return x.new_empty((m, n))

    def head_launch(x, w, s, *, head, decode_graph):
        m, k = x.shape
        assert head and k == 3072 and w is net.lm_head.weight
        assert s is net.lm_head.weight_scale and not torch.is_grad_enabled()
        calls[131072, decode_graph].append(m)
        return x.new_empty((m, 131072), dtype=torch.float32)

    prefix = "vllm.model_executor.kernels.linear."
    spies = {
        prefix + "mxfp8.rdna_mx8_exact": NS(
            scales_exact=lambda w, s: True, rdna_mx8_linear=head_launch
        ),
        prefix + "mxfp4.rdna_mx4_exact": NS(rdna_mx4_linear=launch),
        prefix + "mxfp8.rdna_mx4_dense": NS(rdna_mx4_dense_linear=launch),
    }
    before = list(project())
    state = torch.get_rng_state()
    with patch.dict(sys.modules, spies):
        with patch.object(packed, "warmup_rows", None):
            total = packed.audit(net)
            assert not calls
        assert packed.audit(net) == total
    assert torch.equal(state, torch.get_rng_state())
    assert list(project()) == before
    assert set(shards) == {6144, 3072, 9216}
    for n in shards:
        assert calls[n, True] == list(range(1, decode + 1))
        expected = list(range(1, eager + 1)) + [m for m in (129, 144) if m <= budget]
        assert calls[n, False] == ([1] if n == 9216 else expected)
    assert calls[131072, True] == list(range(1, 49))
    assert calls[131072, False] == list(range(1, eager + 1))
    print(
        f"PASS Mixed decode/verify M1-{decode}, eager M1-{eager}, "
        f"{sum(map(len, before))} identical CPU projection bytes, RNG unchanged"
    )
