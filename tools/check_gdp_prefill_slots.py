# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regression for the gfx950 FlyDSL slot layout at first fused prefill."""

import os
import site
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    os.environ.update(
        VLLM_TARGET_DEVICE="cpu",
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
        FLYDSL_GPU_ARCH="gfx950",
        COMPILE_ONLY="1",
        VLLM_BATCH_INVARIANT="0",
        VLLM_ROCM_ML5_GFX950_GDP_PREFILL="1",
        VLLM_ROCM_ML5_TP1_H24_PIPELINE="0",
    )
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    import torch
    from flydsl.compiler.jit_argument import TorchTensorJitArg

    import vllm

    assert torch.version.cuda is None and torch.version.hip is None
    vllm.__path__.append(str(Path(site.getsitepackages()[0]) / "vllm"))
    from vllm import envs
    from vllm.models.mistral.mistral_large5.amd import gdp
    from vllm.models.mistral.mistral_large5.amd import gfx950_gdp_fused as pf6
    from vllm.v1.attention.backends.gdn_attn import (
        GDNAttentionMetadata,
        GDNAttentionMetadataBuilder,
    )

    envs.disable_envs_cache()
    assert Path(pf6.__file__).is_relative_to(root)
    builder = object.__new__(GDNAttentionMetadataBuilder)
    builder.vllm_config = NS(cache_config=NS(enable_prefix_caching=False))
    builder.use_full_cuda_graph = False

    def check(n, depth, dtype, heads, fragment):
        tokens = 512
        starts = torch.arange(n + 1, dtype=torch.int32) * (tokens // n)
        metadata = GDNAttentionMetadata(
            num_prefills=n,
            num_prefill_tokens=tokens,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=0,
            num_spec_decode_tokens=0,
            num_actual_tokens=tokens,
            non_spec_query_start_loc=starts,
            prefill_query_start_loc=starts,
            prefill_has_initial_state=torch.ones(n, dtype=torch.bool),
        )
        # Leave a nonzero storage offset and poison every speculative column.
        table = torch.full((n + 1, depth + 1), 15, dtype=dtype)
        table[1:, 0] = torch.tensor([3, 9][:n])
        original = table.clone()
        metadata = builder.update_block_table(metadata, table[1:], torch.empty(0))
        view = metadata.prefill_state_indices
        assert view.stride() == (depth + 1,)
        dim = heads * 704
        x = torch.empty((tokens, dim), dtype=torch.bfloat16)
        conv = x.new_empty((16, dim, 3))
        weight = x.new_empty((dim, 4))
        attn = object.__new__(gdp.MistralGDPAttention)
        torch.nn.Module.__init__(attn)
        attn.local_k_heads = attn.local_v_heads = heads
        attn.head_k_dim, attn.head_v_dim, attn.num_householder = 128, 64, 3
        attn.kv_cache = (conv, torch.empty(16, heads, 64, 128))
        attn._conv_state_and_weight = lambda: (conv, weight)
        attn._gates = lambda _: (
            torch.empty(tokens, heads),
            torch.empty(tokens, heads, 3),
        )
        output = x.new_empty((tokens, heads, 64))
        with (
            patch.object(pf6, "_launch_stage_a") as stage_a,
            patch.object(pf6, "_launch_stage_b") as stage_b,
        ):
            attn._forward_non_spec(metadata, x, torch.empty(tokens, heads * 4), output)
        stage_a.assert_called_once()
        stage_b.assert_called_once()
        for stage in (stage_a, stage_b):
            args = stage.call_args.args
            assert len(args) == 12 + int(fragment)
            if fragment:
                assert args[-1] is True
        slots = stage_a.call_args.args[5]
        assert slots is stage_b.call_args.args[5]
        # Exercise FlyDSL's real dynamic-layout check without compiling a kernel.
        TorchTensorJitArg(slots)
        assert slots.dtype == torch.int64 and slots.stride() == (1,)
        assert torch.equal(slots, original[1:, 0].long())
        assert torch.equal(table, original)
        if dtype == torch.int64:
            assert (slots is view) == (depth == 0)

    with (
        patch.object(gdp.rdna_decode, "GFX950", True),
        patch.object(gdp, "async_tensor_h2d", lambda x, device: x),
    ):
        for fragment in (False, True):
            os.environ["VLLM_ROCM_ML5_GFX950_GDP_FRAGMENT"] = str(int(fragment))
            os.environ["VLLM_ROCM_ML5_TP1_PREFILL_FORK"] = "off"
            gdp._gfx950_flydsl_fused.cache_clear()
            entry = gdp._gfx950_flydsl_fused()[0]
            assert entry is (
                pf6.gdp_prefill_fused_gfx950_opt
                if fragment
                else pf6.gdp_prefill_fused_gfx950
            )
            for heads in (24, 12):
                for n in (1, 2):
                    for depth in (3, 2, 1, 0):
                        for dtype in (torch.int32, torch.int64):
                            check(n, depth, dtype, heads, fragment)
            print("PASS 32 GDP layouts, H24/H12, N1/2, MTP3/2/1/AR", entry.__name__)


if __name__ == "__main__":
    main()
