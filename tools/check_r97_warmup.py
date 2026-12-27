# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay R9700 launch selection on CPU without FlyDSL or GPU kernels."""

import ast
import math
import site
import sys
from itertools import product
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
LINEAR = "vllm.model_executor.kernels.linear."


def functions(name, names, **bindings):
    """Load the checkout's Python dispatchers without importing GPU-only builders."""
    path = ROOT.joinpath(*name.split(".")).with_suffix(".py")
    nodes = [
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert len(nodes) == len(names)
    mod = ModuleType(name)
    vars(mod).update(torch=torch, **bindings)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), vars(mod))
    return mod


class TritonSpy:
    def __init__(self, record, name, index):
        self.record, self.name, self.index = record, name, index

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            from vllm.model_executor.warmup.jit_warmup_triton_helper import (
                triton_scalar_specialization_rep as rep,
            )

            # Runtime M shares code within a class. Keep every constexpr and
            # launch option so a change to tiling or split K breaks coverage.
            i = self.index
            self.record(
                (self.name, rep(args[i]), *args[i + 1 :], tuple(kwargs.items()))
            )

        return launch


def mixed(cfg):
    from vllm.models.mistral.mistral_large5.amd import dense_mixed, mlp
    from vllm.triton_utils import triton

    seqs = cfg["max-num-seqs"]
    verify = 1 + cfg["speculative-config"]["num_speculative_tokens"]
    budget = cfg["max-num-batched-tokens"]
    seen = set()

    def factory(name):
        return lambda *key: lambda *args: seen.add((name, *key))

    shared = dict(
        on_gfx1151=lambda: False,
        on_gfx1201=lambda: True,
        _GFX1201_CONFIG={(131072, 3072): (128, 24, 1), (9216, 3072): (128, 24, 1)},
    )
    select = functions(LINEAR + "mxfp8.rdna_wmma", {"_select_config"}, _GFX12=True)
    dense = functions(
        LINEAR + "mxfp8.rdna_mx4_dense",
        {"path", "_skinny", "rdna_mx4_dense_linear"},
        **shared,
        _GFX12=True,
        _select_config=select._select_config,
        WMMA_NT=True,
        WMMA_DECODE="auto",
        PANEL_GATHER=False,
        triton=NS(cdiv=lambda a, b: math.ceil(a / b)),
        relu2_table=lambda device, clamp: torch.empty(
            65536, device=device, dtype=torch.bfloat16
        ),
        _build_wmma=factory("mx4_wmma"),
        _build_splitk_reduce=factory("mx4_reduce"),
        _skinny_mx4=TritonSpy(seen.add, "_skinny_mx4", 5),
        _reduce_splits=TritonSpy(seen.add, "_reduce_splits", 2),
    )
    gdp = functions(
        LINEAR + "mxfp4.rdna_mx4_exact",
        {"operands_ok", "_args", "_wide_args", "rdna_mx4_linear"},
        **shared,
        _build_wmma_1201=factory("gdp"),
        _build_wide_1201=factory("gdp_wide"),
    )
    head = functions(
        LINEAR + "mxfp8.rdna_mx8_exact",
        {"operands_ok", "_args", "_wide_1201", "rdna_mx8_linear"},
        **shared,
        _build_wmma_1201=factory("mx8_wmma_1201"),
        _build_wide_1201=factory("mx8_wide_1201"),
    )
    rdna = NS(_skinny_gemm=TritonSpy(seen.add, "head_eager", 5))
    modules = {mod.__name__: mod for mod in (dense, gdp, head)}
    modules[LINEAR + "mxfp8.rdna"] = rdna

    def shard(n, k, head=False):
        return NS(
            weight=torch.empty(
                n,
                k if head else k // 2,
                device="meta",
                dtype=torch.float8_e4m3fn if head else torch.uint8,
            ),
            weight_scale=torch.empty(n, k // 32, device="meta", dtype=torch.uint8),
        )

    w1, w2, gate, lm = (
        shard(6144, 3072),
        shard(3072, 6144),
        shard(9216, 3072),
        shard(131072, 3072, True),
    )
    block = NS(mlp=NS(w1=w1, w2=w2, clamp_scale=16.0), self_attn=NS(wqkv_gate=gate))
    model = NS(lm_head=lm, get_submodule=lambda path: block)
    targets = ["model.layers.0.mlp.w1", "model.layers.0.self_attn.wqkv_gate"]
    with (
        patch.dict(sys.modules, modules),
        patch.object(torch.cuda, "current_stream", return_value=None),
        patch.object(triton, "cdiv", lambda a, b: math.ceil(a / b), create=True),
        patch.object(mlp, "clamped_relu2", lambda x, scale: x),
    ):
        dense_mixed._warm_mx4(model, targets, seqs * verify, min(128, budget), budget)
        primed = seen.copy()
        shapes = {k[1:8] for k in primed if k[0] == "_skinny_mx4"}
        assert shapes == {
            (rep, n, k, 128, 32, 64, split)
            for rep in (2, 16)
            for n, k, split in ((6144, 3072, 1), (3072, 6144, 2))
        }, shapes
        assert {k[1] for k in primed if k[0] == "mx8_wmma_1201"} == set(range(1, 49))

        def replay(m, graph, body=True):
            seen.clear()
            for layer, fn, opts in [
                (lm, head.rdna_mx8_linear, dict(head=True)),
                (gate, gdp.rdna_mx4_linear, {}),
                (w1, dense.rdna_mx4_dense_linear, dict(relu2=True)),
                (w2, dense.rdna_mx4_dense_linear, {}),
            ]:
                # The logits processor selects sampled rows. Long prompt
                # chunks exercise the body, never a full prompt-sized head.
                if layer is lm and m > 128 or layer is not lm and not body:
                    continue
                w, s = layer.weight, layer.weight_scale
                x = w.new_empty((m, s.shape[1] * 32), dtype=torch.bfloat16)
                out = fn(x, w, s, decode_graph=graph, **opts)
                assert out.shape == (m, w.shape[0])
            assert seen and seen <= primed, (m, graph, seen - primed)

        for c in range(1, seqs + 1):
            for m in range(c, c * verify + 1):
                replay(m, True)
                replay(m, False)
            print(f"PASS c{c} verify/decode M={c}..{c * verify} both modes")
        for m in range(1, 49):
            replay(m, True, body=False)
        for m in range(1, budget + 1):
            replay(m, False)
        print(
            f"PASS {len(primed)} projection keys, MX8 M1..48 + eager M1..128, "
            f"MX4 M1..{budget}, skinny W1/W2 both classes"
        )


def late16(cfg, rank):
    """Replay the exact MXFP8 GDP dispatcher on both TP2 ranks."""
    from vllm.models.mistral.mistral_large5.amd.gfx1201_warmup import (
        warm_mx8_gdp,
        wide_mx8_rows,
    )

    budget = cfg["max-num-batched-tokens"]
    manifest = ROOT / "profiles/train/candidate.yaml"
    spec = "49-224,512-544"
    if manifest.exists():
        train = yaml.safe_load(manifest.read_bytes())
        for name, row in train["rows"].items():
            env = train["env"] | row["env"]
            widths = env.get("VLLM_ROCM_ML5_GFX1201_MX8_WARMUP_ROWS")
            if name.startswith("late16-"):
                assert widths and env["VLLM_ROCM_ML5_GFX1201_JIT_WARMUP"] == "1"
                spec = widths
            else:
                assert not widths
    seen = []
    mod = functions(
        LINEAR + "mxfp8.rdna_mx8_exact",
        {"operands_ok", "_args", "rdna_mx8_linear"},
        on_gfx1201=lambda: True,
        _GFX1201_CONFIG={(9216, 3072): (128, 24, 1)},
        _build_wide_1201=lambda *key: lambda *args: seen.append(key),
    )
    gate = NS(
        weight=torch.empty((9216, 3072), device="meta", dtype=torch.float8_e4m3fn),
        weight_scale=torch.empty((9216, 96), device="meta", dtype=torch.uint8),
    )
    with (
        patch.dict(sys.modules, {mod.__name__: mod}),
        patch.object(torch.cuda, "current_stream", return_value=None),
    ):
        warm_mx8_gdp(gate, spec, budget)
    rows = wide_mx8_rows(spec, budget)
    assert seen == [(m, 9216, 3072, False, 64, 4, True) for m in rows]
    assert set(range(49, 225)) | set(range(512, 545)) <= set(rows)
    assert wide_mx8_rows("50-52,49,50", budget) == [49, 50, 51, 52]
    for bad in ("48", "71-70", "49-", str(budget + 1)):
        try:
            wide_mx8_rows(bad, budget)
        except ValueError:
            continue
        raise AssertionError(bad)
    print(f"PASS TP{rank} late16 MX8 wide GDP {len(rows)} exact widths")


def route_key(call):
    scores, bias, mask, weights, ids, scale, sigmoid, normalize = call.args
    assert scores.dtype == bias.dtype == weights.dtype == torch.float32
    assert ids.dtype == torch.int32 and scale == 2.0
    assert mask is None or mask.dtype == torch.bool
    assert not sigmoid and normalize and call.kwargs == dict(num_warps=1)
    pointers = (scores, bias, mask, weights, ids)
    assert all(
        t is None or t.is_contiguous() and t.device.type == "cpu" for t in pointers
    )
    rows = scores.shape[0]
    assert scores.numel() == rows * 512 and bias.numel() == 512
    assert mask is None or mask.numel() == rows
    assert weights.numel() == ids.numel() == rows * 10
    return tuple(None if t is None else t.data_ptr() % 16 == 0 for t in pointers)


def check_tp2_masks(route, variants):
    """Replay the actual shard slicing without a distributed group or GPU."""
    from vllm.models.mistral.mistral_large5.amd import moe, rdna_decode

    bias = torch.zeros(512)
    mask = torch.zeros(4096, dtype=torch.bool)
    x = torch.empty((4096, 1), dtype=torch.bfloat16)
    scores = torch.ones(4096, 512)

    def select(hidden, logits, topk, renormalize, *, is_padding):
        return rdna_decode.route(logits, bias, is_padding, 2.0)

    for rank in (0, 1):
        offsets = set()
        with (
            patch.object(moe, "get_tensor_model_parallel_rank", return_value=rank),
            patch.object(moe, "get_moe_padding_mask", lambda m: mask[:m]),
            patch.object(
                moe,
                "tensor_model_parallel_all_gather",
                lambda t, dim: torch.cat((t, t), dim),
            ),
        ):
            for m in (*range(512, 545), 1023, 1024, 4095, 4096):
                route.reset_mock()
                moe._tp2_route(
                    x[:m],
                    x[:m],
                    10,
                    True,
                    gate=lambda shard: (scores[: len(shard)], None),
                    route=select,
                )
                call = route.__getitem__.return_value.call_args
                offset = call.args[2].data_ptr() % 16
                offsets.add(offset)
                assert offset == rank * ((m + 1) // 2) % 16
                key = route_key(call)
                assert key in variants, (rank, m, offset, key)
        assert offsets == (set(range(16)) if rank else {0})
        print(f"PASS TP rank {rank} mask offsets mod 16: {sorted(offsets)}")


def generic(cfg):
    from vllm import envs
    from vllm.model_executor.warmup.jit_warmup_triton_helper import (
        triton_scalar_specialization_rep as rep,
    )
    from vllm.models.mistral.mistral_large5.amd import model, rdna_decode
    from vllm.v1.attention.backends.mla.indexer import (
        _BUILD_PREFILL_CHUNK_METADATA_KERNEL as owner,
    )

    budget = cfg["max-num-batched-tokens"]
    config = NS(
        scheduler_config=NS(max_num_batched_tokens=budget),
        parallel_config=NS(
            decode_context_parallel_size=1, cp_kv_cache_interleave_size=1
        ),
        model_config=NS(hf_text_config=NS(routed_scaling_factor=2.0)),
        attention_config=NS(sparse_mla_shard_q=False),
    )
    net = NS(model=NS(embed_tokens=NS(weight=torch.empty(1))))
    process = model.MistralLarge5ForCausalLM.process_weights_after_loading
    with (
        patch.object(model, "GFX1201", True),
        patch("vllm.config.get_current_vllm_config", return_value=config),
        patch.object(owner, "compile") as compile_key,
        patch.object(rdna_decode, "_route") as route,
        patch.object(envs, "VLLM_ROCM_ML5_GFX1201_JIT_WARMUP", False),
    ):
        process(net)
        assert not compile_key.called and not route.__getitem__.called
        envs.VLLM_ROCM_ML5_GFX1201_JIT_WARMUP = True
        process(net)
        keys = {
            (
                k.query_slice_start,
                k.query_slice_stop,
                k.input_variant.is_aligned("uncompressed_seq_lens"),
            )
            for call in compile_key.call_args_list
            for k in call.args
            if k.compress_ratio == 1
            and not k.has_positions
            and k.dcp_world == 1
            and k.input_variant.is_aligned("cu_compressed_seq_lens")
        }
        calls = list(route.__getitem__.return_value.call_args_list)
        variants = {route_key(call) for call in calls}
        check_tp2_masks(route, variants)
        aligned = (True, False)
        expected = set(product(aligned, aligned, (None, True, False), aligned, aligned))
        assert variants == expected, expected - variants
        assert len(calls) == len(expected)
        scores = torch.empty(budget, 512, dtype=torch.float32)
        bias = scores.new_empty(512)
        mask = scores.new_empty(budget + 1, dtype=torch.bool)
        for m in range(1, budget + 1):
            for padding in (None, mask[:m], mask[1 : m + 1]):
                route.reset_mock()
                rdna_decode.route(scores[:m], bias, padding, 2.0)
                route.__getitem__.assert_called_once_with((m,))
                call = route.__getitem__.return_value.call_args
                assert call.args[2] is padding
                assert route_key(call) in variants
            for start in (0, 1, 2, 16):
                for aligned in (True, False):
                    assert (rep(start), rep(start + m), aligned) in keys
        print(
            f"PASS metadata M1..{budget}, {len(keys)} slice/alignment keys, "
            f"route M1..{budget}, {len(variants)} pointer keys, disabled path idle"
        )


def bf16(profiles):
    """Compare real dispatch on meta shards against the load-time keys."""
    from vllm import envs
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import (
        ForwardContext,
        get_forward_context,
        is_forward_context_available,
        override_forward_context,
    )
    from vllm.models.mistral.mistral_large5.amd import model

    seen = set()
    rdna = functions(
        LINEAR + "mxfp8.rdna",
        {"_wide_wmma", "_use_decode_wmma", "_decode_panel"},
        envs=envs,
        triton=NS(cdiv=lambda a, b: math.ceil(a / b)),
        get_forward_context=get_forward_context,
        is_forward_context_available=is_forward_context_available,
        CUDAGraphMode=CUDAGraphMode,
        _skinny_gemm=TritonSpy(seen.add, "skinny", 5),
        _reduce_splits=TritonSpy(seen.add, "reduce", 3),
    )
    name = LINEAR + "mxfp8.rdna_bf16_wmma"
    source = ast.parse(ROOT.joinpath(*name.split(".")).with_suffix(".py").read_text())
    configs = next(
        ast.literal_eval(n.value)
        for n in source.body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "_CONFIG"
    )
    dispatch = functions(
        name,
        {"bf16_linear"},
        _CONFIG=configs,
        _use_decode_wmma=rdna._use_decode_wmma,
        _decode_panel=rdna._decode_panel,
        _wide_wmma=rdna._wide_wmma,
        _build_bf16_wmma=lambda *key: lambda *args: seen.add(("bf16_wmma", *key)),
    )
    eager = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    for profile, cfg in profiles.items():
        extra = cfg.get("additional-config", {})
        tier = extra.get("ml5_dense", {}).get("tier")
        layers = [
            NS(weight=torch.empty(shape, dtype=torch.bfloat16, device="meta"))
            for shape in configs
        ]
        head = next(layer for layer in layers if layer.weight.shape[0] == 131072)
        if tier:
            head.weight = head.weight.to(torch.float8_e4m3fn)
        if tier == "dense_mxfp8":
            layers.append(
                NS(
                    weight=torch.empty(
                        9216, 3072, dtype=torch.float8_e4m3fn, device="meta"
                    )
                )
            )
        layers.append(
            NS(
                weight=torch.empty_strided(
                    (48, 3072), (3080, 1), device="meta", dtype=torch.bfloat16
                )
            )
        )
        net = NS(lm_head=head, modules=layers.__iter__, model=NS(embed_tokens=head))
        process = model.MistralLarge5ForCausalLM.process_weights_after_loading
        seen.clear()
        with (
            patch.dict(sys.modules, {name: dispatch}),
            patch.object(torch.cuda, "current_stream", return_value=None),
            patch.object(model, "GFX1201", True),
            patch.object(model, "INVARIANT", True),
            patch.object(model, "warmup_gfx1201"),
            patch(
                "vllm.config.get_current_vllm_config",
                return_value=NS(additional_config=extra),
            ),
            patch.object(envs, "VLLM_ROCM_ML5_GFX1201_JIT_WARMUP", False),
        ):
            process(net)
            assert not seen
            envs.VLLM_ROCM_ML5_GFX1201_JIT_WARMUP = True
            with override_forward_context(eager):
                process(net)
                assert get_forward_context() is eager
            if tier == "dense_mxfp4_mixed":
                assert not seen
                continue
            primed = seen.copy()
            for layer in layers:
                w = layer.weight
                if w.dtype != torch.bfloat16:
                    continue
                n, k = w.shape
                ms = {
                    t[1]
                    for t in primed
                    if t[0] == "bf16_wmma" and t[2:5] == (n, k, w.stride(0))
                }
                assert ms == set(range(1, 49)), (profile, n, k, ms)
                x = w.new_empty((128, k))
                for ctx, end in ((None, 48), (eager, 128)):
                    with override_forward_context(ctx):
                        for m in range(1, end + 1):
                            seen.clear()
                            y = dispatch.bf16_linear(x[:m], w, head=layer is head)
                            assert y.shape == (m, n)
                            assert seen and seen <= primed, (
                                profile,
                                n,
                                k,
                                m,
                                seen - primed,
                            )
            assert any(t[0] == "bf16_wmma" and t[5] for t in primed) == (tier is None)
            print(f"PASS {profile} BF16 M1..48, eager M1..128, {len(primed)} keys, off")


def convolution(profiles, rank):
    """Compare compile-only calls with the production GPU wrapper on CPU."""
    from vllm import envs
    from vllm.model_executor.layers.mamba.ops import causal_conv1d as conv
    from vllm.model_executor.warmup.jit_warmup_triton_helper import (
        triton_scalar_specialization_rep as rep,
    )
    from vllm.models.mistral.mistral_large5.amd import gdp
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID

    def key(call):
        args = call.args
        pointers = tuple(
            None
            if t is None
            else (t.dtype, t.data_ptr() % 16 == 0, t.untyped_storage().nbytes() < 2**31)
            for t in args[:10]
        )
        options = {k: v for k, v in call.kwargs.items() if k != "grid"}
        # Only the token strides are dynamic i64 arguments. Slicing
        # the gate off QKVG leaves a 9216 stride instead of packed 8448.
        scalars = list(args[10:])
        scalars[3] = rep(scalars[3])
        scalars[11] = rep(scalars[11])
        return pointers, scalars, options

    for depth in sorted(
        {0}
        | {
            cfg["speculative-config"]["num_speculative_tokens"]
            for cfg in profiles.values()
        }
    ):
        dim = 8448
        stride = 1858560 if depth == 0 else 2280960
        raw = torch.full((2, 1, 1, stride * 2), 37, dtype=torch.int8)
        layer = object.__new__(gdp.MistralGDPAttention)
        torch.nn.Module.__init__(layer)
        layer.num_spec = depth
        layer.get_state_shape = lambda depth=depth, dim=dim: (
            (3 + depth, dim),
            (12, 64, 128),
        )
        layer.get_state_dtype = lambda: (torch.bfloat16, torch.float32)
        layer.conv1d = NS(weight=torch.ones(dim, 4, dtype=torch.bfloat16))
        with (
            patch.object(gdp.rdna_decode, "GFX1201", True),
            patch.object(gdp, "is_conv_state_dim_first", return_value=False),
            patch.object(envs, "VLLM_ROCM_ML5_GFX1201_JIT_WARMUP", False),
            patch.object(conv, "_causal_conv1d_fwd_kernel") as kernel,
            patch("vllm.logger._print_info_once") as logged,
        ):
            layer.bind_kv_cache(raw)
            assert not kernel.warmup.called and not logged.called
            envs.VLLM_ROCM_ML5_GFX1201_JIT_WARMUP = True
            layer.bind_kv_cache(raw)
            assert not kernel.__getitem__.called and bool((raw == 37).all())
            state, weight = layer._conv_state_and_weight()
            assert state.stride() == (stride, 1, dim)
            primed = [key(call) for call in kernel.warmup.call_args_list]
            assert len(primed) == len({1, depth + 1})
            assert "R9700 GDP conv warm-up complete" in logged.call_args.args[1]
            gpu = functions(
                conv.__name__,
                {"causal_conv1d_fn"},
                PAD_SLOT_ID=PAD_SLOT_ID,
                NULL_BLOCK_ID=NULL_BLOCK_ID,
                _causal_conv1d_fwd_kernel=kernel,
                current_platform=NS(is_arch_support_pdl=lambda: False),
                triton=NS(next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
            )
            ptr = torch.zeros(2, dtype=torch.int32)
            meta = NS(nums_dict={}, batch_ptr=ptr, token_chunk_offset_ptr=ptr)
            for step in (1, depth + 1):
                slots = torch.ones(2, step, dtype=torch.int32)[:, 0]
                for m, pitch in product((1, 8, 129, 1024, 4096), (dim, 9216)):
                    x = torch.empty(m, pitch, dtype=torch.bfloat16)[:, :dim].T
                    gpu.causal_conv1d_fn(
                        x,
                        weight,
                        None,
                        state,
                        ptr,
                        slots,
                        torch.zeros(2, dtype=torch.bool),
                        metadata=meta,
                    )
                    runtime = key(kernel.__getitem__.return_value.call_args)
                    assert runtime in primed, (runtime, primed)
            print(
                f"PASS TP{rank} GDP _causal_conv1d_fwd_kernel MTP{depth}, "
                f"page stride {stride}, slots 1/{depth + 1}, cache unchanged"
            )


def gemv(rank):
    from vllm import envs
    from vllm.model_executor.kernels.linear.mxfp8 import rdna

    seen = set()
    fly = functions(
        LINEAR + "mxfp8.rdna_flydsl",
        {"flydsl_gemv"},
        _build_mxfp8=lambda *key: lambda *args: seen.add(key),
    )
    process = rdna.RdnaMxfp8LinearKernel.process_weights_after_loading
    with (
        patch.object(rdna, "_ON_GFX1201", True),
        patch.object(rdna, "_flydsl_gemv", return_value=fly.flydsl_gemv),
        patch.object(rdna, "_prepare_wmma"),
        patch.object(torch.cuda, "current_stream", return_value=None),
        patch.object(envs, "VLLM_ROCM_RDNA_INVARIANT", True),
        patch.object(envs, "VLLM_ROCM_ML5_GFX1201_JIT_WARMUP", False),
        patch("vllm.logger._print_info_once") as logged,
    ):
        # Include the TP-sharded MTP input, a non-fixed split Q/KV fixture,
        # a biased shard and an invariant WMMA control.
        for n, k, bias, split in [
            (3072, 3072, None, 0),
            (3584, 3072, None, 3072),
            (1024, 3072, torch.float32, 0),
            (6144, 3072, None, 0),
        ]:
            w = torch.empty(n, k, device="meta", dtype=torch.float8_e4m3fn)
            s = torch.empty(n, k // 32, device="meta", dtype=torch.uint8)
            layer = torch.nn.Module()
            layer.weight = torch.nn.Parameter(w, requires_grad=False)
            layer.weight_scale = torch.nn.Parameter(s, requires_grad=False)
            layer.bias = (
                None if bias is None else torch.empty(n, device="meta", dtype=bias)
            )
            if split:
                layer.num_heads = split // 128
                layer.head_size = 128
            seen.clear()
            logged.reset_mock()
            envs.VLLM_ROCM_ML5_GFX1201_JIT_WARMUP = False
            process(None, layer)
            assert not seen and not logged.called
            envs.VLLM_ROCM_ML5_GFX1201_JIT_WARMUP = True
            process(None, layer)
            primed = seen.copy()
            if (n, k) in rdna._TP2_SHAPES:
                assert not primed
                continue
            assert logged.called and all(
                "R9700 MXFP8 GEMV warm-up complete" in c.args[1]
                for c in logged.call_args_list
            )
            views = [(w, s, layer.bias)]
            if bias:
                views.append((w, s, None))
            if split:
                views.extend(
                    [(w[:split], s[:split], None), (w[split:], s[split:], None)]
                )
            seen.clear()
            for weight, scale, b in views:
                if weight.shape in rdna._TP2_SHAPES:
                    continue
                for m in range(1, 9):
                    x = torch.empty(m, k, dtype=torch.bfloat16, device="meta")
                    rdna._rdna_mxfp8_linear(x, weight, scale, b)
            assert seen == primed and {key[0] for key in seen} == set(range(1, 9))
    print(f"PASS TP{rank} MXFP8 GEMV M1-8 including proposal, split Q/KV and bias")


def experts(rank):
    from vllm import envs
    from vllm.models.mistral.mistral_large5.amd import mxfp4_routed_experts as loader

    seen = set()

    def build(name):
        return lambda *key: lambda *args: seen.add((name, *key))

    common = dict(rdna_decode=NS(INVARIANT=True), _NEG_2_LOG2E=-2.88539)
    amd = loader.__package__ + "."
    wmma = functions(
        amd + "rdna_mxfp4_wmma",
        {"_compact_sort", "grouped_wmma"},
        _build_compact_sort=build("sort"),
        _build_wmma=build("wmma"),
        **common,
    )
    zs = functions(
        amd + "rdna_mxfp4_zskip_gfx1201",
        {"grouped_wmma_zskip"},
        _build_zskip_w2_fma_gfx1201=build("zskip"),
        _ROUTE_DIRECT=0,
        _ROUTE_SORTED=1,
        nt_aux=lambda _: 1,
        **common,
    )
    zs.repack_w2_k_major = lambda w, s: (w, s)
    zs.rdna_mxfp4_experts_zskip_gfx1201 = object()
    method = NS(
        packed=True,
        moe_kernel=object(),
        moe=NS(
            hidden_dim=768,
            intermediate_size_per_partition=2048,
            experts_per_token=10,
            moe_parallel_config=NS(tp_size=2),
            moe_backend="auto",
        ),
    )
    process = loader.MistralMxfp4Mxfp8BF16MoEMethod.process_weights_after_loading
    # The builders only inspect the layout. Keep expert bytes uninitialized.
    layer = NS(num_experts=512)
    for key, n, k in [("w13", 2048, 768), ("w2", 768, 2048)]:
        setattr(layer, key + "_weight", torch.empty(512, n, k // 2, dtype=torch.uint8))
        setattr(
            layer,
            key + "_weight_scale",
            torch.empty(512, n, k // 32, dtype=torch.uint8),
        )
    config = NS(speculative_config=None)
    with (
        patch.dict(sys.modules, {wmma.__name__: wmma, zs.__name__: zs}),
        patch.object(loader, "GFX1201", True),
        patch.object(
            loader, "get_layerwise_info", return_value=NS(loaded_weights=False)
        ),
        patch.object(loader, "replace_parameter"),
        patch.object(torch.cuda, "current_stream", return_value=None),
        patch("vllm.config.get_current_vllm_config_or_none", return_value=config),
        patch.object(envs, "VLLM_ROCM_ML5_GFX1201_JIT_WARMUP", False),
        patch.object(envs, "VLLM_MISTRAL_GFX1201_W2_ZSKIP", False),
        patch("vllm.logger._print_info_once") as logged,
    ):
        for k_major in (True, False):
            envs.VLLM_MISTRAL_GFX1201_W2_ZSKIP = k_major
            for flag, depth in [(False, 0), (True, 3), (True, 2), (True, 0)]:
                layer._already_called_process_weights_after_loading = False
                config.speculative_config = (
                    NS(num_speculative_tokens=depth) if depth else None
                )
                envs.VLLM_ROCM_ML5_GFX1201_JIT_WARMUP = flag
                seen.clear()
                logged.reset_mock()
                process(method, layer)
                if not flag or depth:
                    assert not seen
                    continue
                assert "R9700 AR expert warm-up complete" in logged.call_args.args[1]
                primed = seen.copy()
                assert {key for key in primed if key[0] == "sort"} == {
                    ("sort", 512, 16),
                    ("sort", 512, 48),
                }
                seen.clear()
                run = zs.grouped_wmma_zskip if k_major else wmma.grouped_wmma
                for m in range(1, 49):
                    run(
                        torch.zeros(m, 768, dtype=torch.bfloat16),
                        layer.w13_weight,
                        layer.w13_weight_scale,
                        layer.w2_weight,
                        layer.w2_weight_scale,
                        torch.arange(m * 10, dtype=torch.int32).reshape(m, 10),
                        torch.ones(m, 10),
                        16.0,
                    )
                assert seen == primed and len(seen) == 6, (rank, seen, primed)
    print(f"PASS TP{rank} AR sort and WMMA M1-48 both W2 layouts, off and MTP2/3")


def main():
    assert __debug__ and torch.version.hip is torch.version.cuda is None
    sys.path.insert(0, str(ROOT))
    import vllm

    vllm.__path__.append(str(Path(site.getsitepackages()[0]) / "vllm"))
    assert Path(vllm.__file__).is_relative_to(ROOT)
    profiles = {
        name: yaml.safe_load((ROOT / f"profiles/{name}.yaml").read_bytes())
        for name in (
            "released",
            "released-burst",
            "late16",
            "late16-a4",
            "late16-a8",
            "late16-prob",
            "c8-warm",
            "mixed",
            "mixed-burst",
        )
    }
    # Load the real hook modules before temporary GPU builder replacements.
    import importlib

    for leaf in ("gfx1201_warmup", "mxfp4_routed_experts"):
        importlib.import_module("vllm.models.mistral.mistral_large5.amd." + leaf)
    bf16(profiles)
    for rank in range(2):
        with patch(
            "vllm.distributed.parallel_state.is_local_first_rank",
            return_value=rank == 0,
        ):
            late16(profiles["late16-prob"], rank)
            gemv(rank)
            experts(rank)
            convolution(profiles, rank)
    for name in ("mixed", "mixed-burst"):
        cfg = profiles[name]
        print(name, flush=True)
        generic(cfg)
        mixed(cfg)


if __name__ == "__main__":
    main()
