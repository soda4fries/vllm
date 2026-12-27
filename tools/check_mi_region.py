# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU dispatch and cache ownership test for MI region attention and K1."""

import os
import site
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
REGION = "VLLM_ROCM_ML5_MI_REGION_ATTN"
PIN = "VLLM_ROCM_ML5_PIN_INDUCTOR_CONFIGS"
K1 = "VLLM_ROCM_ML5_TOKEN_MQA"


def check():
    sys.path.insert(0, str(ROOT))
    import torch

    import vllm

    assert torch.version.hip is torch.version.cuda is None
    assert Path(vllm.__file__).is_relative_to(ROOT)
    vllm.__path__.append(str(Path(site.getsitepackages()[0]) / "vllm"))
    from vllm import envs
    from vllm.model_executor.kernels.linear.mxfp8.aiter import (
        AiterFlyDSLMxfp8LinearKernel,
    )
    from vllm.models.mistral.mistral_large5.amd import (
        gfx950_attn_region as region,
    )
    from vllm.models.mistral.mistral_large5.amd import (
        gfx950_token_mqa as k1,
    )
    from vllm.models.mistral.mistral_large5.amd import (
        indexer,
    )
    from vllm.models.mistral.mistral_large5.amd import (
        sparse_mqa as sparse,
    )

    envs.disable_envs_cache()
    for key in (
        REGION,
        PIN,
        K1,
        "VLLM_ROCM_ML5_TP2_PREFILL_WARMUP",
        "VLLM_ROCM_ML5_INDEX_TOPK",
        "VLLM_ROCM_ML5_MQA_AHEAD",
    ):
        os.environ.pop(key, None)
    assert not getattr(envs, REGION) and getattr(envs, K1) == "off"
    parallel = NS(
        world_size_across_dp=1, tensor_parallel_size=1, prefill_context_parallel_size=1
    )
    ctx = NS(no_compile_layers={}, cudagraph_runtime_mode=region.CUDAGraphMode.FULL)
    cfg = NS(
        parallel_config=parallel,
        model_config=NS(architecture="MistralLarge5"),
        compilation_config=NS(
            static_forward_context=ctx.no_compile_layers, splitting_ops=["other"]
        ),
    )
    impl = NS(
        octave_fmt=None,
        is_fp8=True,
        fp8_kv_cache_scale_floor=1e-6,
        kv_cache_written=False,
        mqa_ahead=False,
        scale=1.0,
        dcp_world_size=1,
        decode_kernel=Mock(),
        kernel=Mock(),
    )
    proj = Mock(scheme=NS(ocp_mx_linear=Mock(spec=AiterFlyDSLMxfp8LinearKernel)))
    cache = torch.empty(1, 1, 16, 256)
    topk = torch.empty(129, 2048, dtype=torch.int32)
    layer = Mock(impl=impl, topk_indices_buffer=topk)
    idx = Mock(
        n_heads=4,
        head_dim=128,
        topk_tokens=2048,
        n_heads_padded=16,
        k_cache=NS(prefix="index", kv_cache=torch.empty(1)),
        wq_b=proj,
        wk_weights_proj=NS(weight=torch.empty(1, dtype=torch.bfloat16)),
        topk_indices_buffer=topk,
    )
    attn = NS(
        indexer=idx,
        attn=layer,
        qkv_proj=proj,
        skip_topk=False,
        q_size=4096,
        kv_size=256,
        v_size=256,
        o_proj=lambda out: (out, None),
    )
    fly = Mock(KEY_ROWS=4)
    fly_name = region.__package__ + ".gfx950_attn_region_fly"
    assert fly_name not in sys.modules
    with ExitStack() as stack:
        enter = stack.enter_context
        enter(patch.object(region, "GFX950", True))
        enter(patch.object(region, "get_forward_context", return_value=ctx))
        attention = enter(patch.object(region, "_attention"))
        enter(patch.object(region, "_report"))
        enter(
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False)
        )
        enter(patch.dict(sys.modules, {fly_name: fly}))
        front = enter(
            patch.object(torch.ops.vllm, "ml5_attn_front", wraps=region._front)
        )
        score = enter(patch.object(torch.ops.vllm, "ml5_attn_index"))
        mx8 = enter(patch.object(region, "_mx8"))
        enter(patch.object(region, "mxfp8_e4m3_quantize", return_value=(None, None)))
        enter(patch.object(region, "query_norm"))
        enter(patch.object(region, "key_norm"))
        enter(patch.object(region, "rocm_unquantized_gemm_impl"))
        index_write = enter(patch.object(indexer, "_indexer_k_cache_write"))
        fp8 = enter(patch.object(sparse, "write_fp8_rows"))
        bf16 = enter(patch.object(sparse, "write_bf16_rows"))
        enter(patch.object(sparse, "flat_kv_row_view", return_value=(cache, 16)))
        remap = enter(
            patch.object(
                sparse,
                "triton_convert_req_index_to_global_index",
                return_value=(topk, None),
            )
        )
        enter(patch.object(k1, "_zero_row"))
        enter(patch.object(k1, "num_compute_units", return_value=256))
        fused = enter(patch.object(k1, "run"))
        os.environ[REGION] = "1"
        assert region.register(cfg, attn, "a") is None
        os.environ[PIN] = "1"
        parallel.tensor_parallel_size = 2
        assert region.register(cfg, attn, "a") is None
        parallel.tensor_parallel_size = 1
        assert not ctx.no_compile_layers

        def step(m, mode="decode"):
            for spy in (
                front,
                score,
                fly,
                idx,
                fp8,
                bf16,
                index_write,
                fused,
                remap,
                impl.kernel,
                impl.decode_kernel,
            ):
                spy.reset_mock()
            slots = torch.arange(m)
            count = m - int(mode == "prefill")
            ctx.attn_metadata = {
                "index": NS(
                    num_prefills=int(count != m),
                    num_decode_tokens=count,
                    slot_mapping=slots,
                    decode=NS(requires_padding=mode == "padding", seq_lens=slots),
                )
            }
            attention.return_value = (cache[:, 0], slots)
            meta = NS(
                num_actual_tokens=m,
                num_decode_tokens=count,
                token_to_req=slots.int(),
                block_table=torch.zeros(m, 1, dtype=torch.int32),
            )
            x = torch.empty(m, 3072, dtype=torch.bfloat16)
            hidden = region.QuantizedActivation(
                x, x, x.dtype, x.shape, region.kMxfp8Dynamic
            )
            qkv = x.new_empty(m, attn.q_size + 512)
            fly.project.return_value = (qkv, x, x)
            proj.return_value = (qkv, None)
            mx8.return_value = qkv

            def attend(q, k, v):
                sparse.SparseMQAImpl.do_kv_cache_update(impl, layer, k, v, cache, slots)
                assert not impl.kv_cache_written
                q = q.view(m, attn.q_size // 256, 256)
                out = torch.empty_like(q)
                fused.return_value = out
                return sparse.SparseMQAImpl.forward(
                    impl, layer, q, k, v, cache, meta, out
                )

            layer.side_effect = attend
            sparse.MistralSparseMQAAttention.forward(attn, hidden, x)
            limit = 32 if parallel.tensor_parallel_size == 1 else 8
            bundle = enabled and mode == "decode" and 1 <= m <= limit and m != 16
            if enabled:
                assert front.call_args.args[-2] == attn.q_size + 512
            use_k1 = token and count == m and 65 <= m <= 128
            assert front.call_count == score.call_count == int(enabled)
            assert fly.project.call_count == fly.store.call_count == int(bundle)
            assert fly.store.call_count + idx.call_count + index_write.call_count == 1
            assert fly.store.call_count + fp8.call_count + bf16.call_count == 1
            assert fused.call_count == int(use_k1)
            ahead = impl.mqa_ahead and count == m and m <= 8 and trusted
            assert remap.call_count == int(not use_k1 and not ahead)
            if impl.mqa_ahead:
                assert fast.call_count == int(ahead)
                if ahead:
                    assert fast.call_args.kwargs == {"prefix_guaranteed": True}
                fast.reset_mock()
            assert impl.kernel.call_count == int(count != m)
            assert impl.decode_kernel.call_count == int(
                not use_k1 and not ahead and count == m
            )

        for enabled in (False, True):
            os.environ[REGION] = str(int(enabled))
            attn.region_name = region.register(cfg, attn, "a")
            assert (attn.region_name is not None) == enabled
            for token in (False, True):
                os.environ[K1] = "flydsl" if token else "off"
                impl.token_mqa = k1.enabled(16)
                assert impl.token_mqa == token
                for impl.is_fp8 in (True, False):
                    for m in (*range(1, 130), 4, 128, 32, 65, 1, 16):
                        step(m)
                    step(4, "padding")
                    step(4, "prefill")
                    step(128, "prefill")
                print(
                    f"PASS region={enabled} K1={token} FP8/BF16 M1-129, "
                    "transitions, padding, prefill, one write per cache"
                )

        enabled = True
        os.environ[REGION] = "1"
        # The TP2 drafter may receive BF16 directly while tracing. TP1 must
        # keep the old quantized-only entry, including under torch.compile.
        x = torch.empty(4, 3072, dtype=torch.bfloat16)
        for tp in (1, 2):
            parallel.world_size_across_dp = parallel.tensor_parallel_size = tp
            attn.q_size = 4096 // tp
            for draft in (False, True):
                cfg.model_config.architecture = (
                    "MistralLarge5MTP" if draft else "MistralLarge5"
                )
                attn.region_name = region.register(cfg, attn, "a")
                assert attn.region_name and attn.region_rows == (32 if tp == 1 else 8)
                assert attn.region_mean_fma == (draft if tp == 2 else not draft)
                assert not region.supported(attn, x, None)
                with patch.object(torch.compiler, "is_compiling", return_value=True):
                    assert region.supported(attn, x, None) == (tp == 2 and draft)
        token = impl.token_mqa = impl.is_fp8 = False
        impl.mqa_ahead = True
        fast = Mock()
        enter(
            patch.dict(
                sys.modules,
                {region.__package__ + ".gfx950_mqa_ahead": NS(sparse_mqa_ahead=fast)},
            )
        )
        for stable, same_buffer in ((True, True), (True, False), (False, True)):
            trusted = stable and same_buffer
            layer.topk_indices_buffer = topk.clone()
            idx.indexer_op = NS(
                stable_topk=stable,
                topk_indices_buffer=layer.topk_indices_buffer if same_buffer else topk,
            )
            sparse._mark_prefix_topk(idx, layer.topk_indices_buffer)
            for m in (1, 2, 4, 8, 9, 16, 32):
                step(m)
            step(4, "prefill")
        print("PASS TP1/TP2 target and drafter, MQA ahead only on trusted decode rows")

        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

        pick = Mock()
        enter(
            patch.dict(
                sys.modules,
                {region.__package__ + ".gfx950_index_topk_fly": NS(index_topk=pick)},
            )
        )
        enter(patch.object(ops, "_decode_logits_workspace"))
        enter(patch.object(region, "index_logits"))
        stable = enter(patch.object(rocm_aiter_ops, "indexer_top_k_decode"))
        for custom in (False, True):
            os.environ["VLLM_ROCM_ML5_INDEX_TOPK"] = str(int(custom))
            for tp, m in ((1, 4), (1, 8), (1, 32), (2, 4), (2, 8)):
                parallel.world_size_across_dp = parallel.tensor_parallel_size = tp
                attn.q_size = 4096 // tp
                attn.region_name = region.register(cfg, attn, "a")
                slots = torch.arange(m)
                attention.return_value = (cache[:, 0], slots)
                ctx.attn_metadata = {
                    "index": NS(
                        num_prefills=0,
                        num_decode_tokens=m,
                        slot_mapping=slots,
                        decode=NS(
                            requires_padding=False, seq_lens=slots, block_table=slots
                        ),
                    )
                }
                region._index(
                    x.new_empty(m, 3072),
                    x.new_empty(m, 512),
                    x.new_empty(m, 132),
                    topk,
                    attn.region_name,
                )
                assert pick.called == (custom and m <= 8)
                assert stable.called != pick.called
                if stable.called:
                    assert stable.call_args.kwargs["stable"]
                stable.reset_mock()
                pick.reset_mock()
        print("PASS stable top-k by default, opt-in replacement M1-8, M32 fallback")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    check()
