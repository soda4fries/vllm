# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline CPU differential against a fresh export of the pinned release."""

import json
import os
import site
import subprocess
import sys
import tempfile
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

REF = "e63f1fd760c3ad0786923bc0f691ec410c9d5b50"
LATE = {16, 18, 19, 20, 21, 23, 24, 25, 26, 28, 29, 30, 31, 33, 34, 35, 37, 38, 39}


def child(root, result, trunk):
    sys.path.insert(0, str(root))
    import vllm

    # Only the CPU extension binaries come from the installed wheel.
    vllm.__path__.append(str(Path(site.getsitepackages()[0]) / "vllm"))
    import torch

    from vllm import envs
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import override_forward_context
    from vllm.model_executor.kernels import linear
    from vllm.model_executor.layers import logits_processor as lp
    from vllm.models.mistral.mistral_large5.amd import gdp, mlp, model, moe, sparse_mqa
    from vllm.platforms.interface import PlatformEnum
    from vllm.v1.worker.gpu import model_runner
    from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

    for mod in (vllm, envs, linear, model, gdp, mlp, lp, model_runner):
        assert Path(mod.__file__).is_relative_to(root), mod
    assert torch.version.hip is None and torch.version.cuda is None
    print("Imported", model.__file__, torch.__version__, flush=True)
    spec = NS(use_multi_module_mtp=lambda: False, num_speculative_tokens=3)
    registry = linear._POSSIBLE_MXFP4_KERNELS[PlatformEnum.ROCM]
    log = [
        MTPSpeculatorConfig.specialize(spec).speculator_class,
        [cls.__name__ for cls in registry],
    ]
    mtp = object.__new__(MTPSpeculator)
    mtp.model = NS(draft_vocab_ids=True, logits_processor=NS(head_dtype=torch.bfloat16))
    cfg = NS(
        additional_config={},
        model_config=NS(head_dtype=torch.float32),
        speculative_config=NS(draft_sample_method="greedy"),
    )
    log.append(str(mtp.draft_logits_spec(cfg)))
    cfg.additional_config["gfx1201_draft_vocab"] = "release-vocab"
    log.append(str(mtp.draft_logits_spec(cfg)))
    payload = bytearray()

    def save(x):
        payload.extend(x.contiguous().view(torch.uint8).numpy().tobytes())

    class Projection:
        quant_method = NS()

        def __init__(self, name, n):
            self.name = name
            self.weight = torch.arange(n * 8, dtype=torch.bfloat16).view(n, 8) / 128

        def __call__(self, x):
            log.append(self.name)
            return x @ self.weight.T, None

    class Attention:
        tp_size = 1
        output_dim = 8
        q_dim = k_dim = v_dim = 8
        prefix = "test"
        fuse_gdp_projections = fuse_gfx1201_prefill = False
        wqkv_gate = Projection("qkv", 32)
        w_decay_beta = Projection("decay", 2)
        o_proj = Projection("out", 8)

        def o_norm(self, x, y):
            return x + y

    def core(qkv, decay, out, **kwargs):
        log.append("gdp_core")
        out.copy_(qkv[:, :8] + decay[:, :1])

    def sample(logits, batch, *args, **kwargs):
        log.append("verify" if args else "sample")
        save(logits)
        return NS(num_sampled=1, num_rejected=0)

    head = Projection("head", 19)
    head.tp_size = 1
    head.quant_method = lp.UnquantizedEmbeddingMethod()
    proc = object.__new__(lp.LogitsProcessor)
    proc.org_vocab_size = 17
    proc.head_dtype = torch.float32

    def compute(x):
        log.append("head")
        return proc._get_logits(x, head, None)

    runner = NS(
        batch_sharder=None,
        masked_token_ids=None,
        sampler=sample,
        model_state=NS(
            select_sample_hidden_states=lambda x, b: x, compute_sample_logits=compute
        ),
        rejection_sampler=sample,
        speculator=NS(draft_logits=None),
        draft_early_exit=None,
    )
    ffn = NS(w1=Projection("w1", 8), w2=Projection("w2", 8), clamp_scale=16.0)

    def route(a, b):
        log.append("route")
        return a + b

    def norm(x):
        log.append("latent_norm")
        return x * 0.5

    def event(name):
        return NS(
            record=lambda: log.append(name + ".record"),
            wait=lambda: log.append(name + ".wait"),
        )

    experts = NS(
        tp1_mixer_overlap=False,
        tp1_prefill_fork=None,
        prefill_overlap=False,
        overlap_max_rows=32,
        side="side",
        start=event("start"),
        done=event("done"),
        name="experts",
        tp2_shared=False,
        tp2_router=False,
        merge_reductions=False,
        overlap=True,
        norm_in_route=False,
        route_weight=None,
        route_small=False,
        gate=lambda x: (x, None),
        routed_expert_down_proj=lambda x: (x, None),
        experts=route,
        shared_experts=lambda x: x,
        routed_expert_norm=norm,
        routed_expert_up_proj=lambda x: (x, None),
    )
    experts.local_route = moe.MistralLatentMoE.local_route.__get__(experts)
    attn = Attention()
    attn.paired_moe = None
    attn._forward_core = core
    ctx = NS(
        no_compile_layers={"test": attn, "experts": experts},
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )
    with (
        override_forward_context(ctx),
        patch.object(moe, "tensor_model_parallel_all_reduce", lambda x: x),
        patch.object(torch.cuda, "stream", lambda _: nullcontext()),
        patch.object(torch.cuda, "current_stream", return_value="main"),
        patch.object(torch.Tensor, "record_stream", lambda _, s: log.append(s)),
        patch.object(
            torch.ops.vllm,
            "mistral_large5_amd_gdp_attention",
            gdp.mistral_large5_amd_gdp_attention,
        ),
    ):
        for m in (1, 2, 3, 4, 5, 16, 32, 48, 49, 128, 512, 2048, 8192):
            x = (torch.arange(m * 8).view(m, 8) % 23 - 11).to(torch.bfloat16) / 16
            local = moe._fork(x, 8, "experts")
            save(gdp.MistralGDPAttention.forward(attn, None, x))
            save(
                sparse_mqa.SparseMQAImpl.forward(
                    None, NS(), x, x, x, x, None, torch.empty_like(x)
                )
            )
            for routed_input in (local, None):
                routed, _ = moe.MistralLatentMoE.forward(experts, x, x, x, routed_input)
                assert torch.equal(routed, x)
                save(routed)
            save(mlp.ClampedReLU2FeedForward.forward(ffn, x))
            model_runner.GPUModelRunner.sample(
                runner, x, NS(num_reqs=1, num_draft_tokens=m - 1), None
            )
    from vllm.model_executor.layers import lossless_pack
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    with (
        patch.dict(os.environ, VLLM_ROCM_LOSSLESS_PACK="1"),
        patch.object(lossless_pack, "pack_model", lambda mod: log.append("pack")),
    ):
        envs.disable_envs_cache()
        finalize_model_weights(torch.nn.Module())
    assert log[-1] == "pack"
    result.write_bytes(payload)
    result.with_suffix(".json").write_text(json.dumps(log))
    keys = set(envs.environment_variables)
    if not trunk:
        result.with_suffix(".keys").write_text(json.dumps(sorted(keys)))
        return
    added = keys - set(json.loads(result.with_name("release.keys").read_text()))
    assert added
    assert not envs.VLLM_ROCM_ML5_GFX950_GDP_PREFILL
    assert not keys.intersection(
        {
            "VLLM_ROCM_ML5_GFX950_GDP_MIXED_SPEC",
            "VLLM_ROCM_ML5_TP1_H24_SCAN",
            "VLLM_ROCM_ML5_TP1_PF4_OVERLAP",
        }
    )
    assert not moe.gfx950_sum_norm.ENABLED
    assert "VLLM_ROCM_ML5_LATE_EXPERTS" not in keys
    assert not any(
        key.endswith(
            (".gfx950_gdp_conv_window", ".gfx950_mx8_act", ".gfx950_mx8_act_bmm")
        )
        for key in sys.modules
    )
    options = {
        "VLLM_ROCM_ML5_OP7_SUM_NORM": "fly",
        "VLLM_ROCM_ML5_WINDOW_CONV": "flydsl",
        "VLLM_ROCM_ML5_ROUTE_GLUE": "flydsl",
        "VLLM_ROCM_ML5_TOKEN_MQA": "flydsl",
        "VLLM_ROCM_ML5_WRN_FAST": "flydsl",
        "VLLM_ROCM_ML5_TP1_GDP_EXPERT_OVERLAP": "all",
        "VLLM_ROCM_ML5_TP1_PREFILL_FORK": "prep",
        "VLLM_ROCM_ML5_GFX950_CERTIFIED_HEAD": "flydsl",
        "VLLM_ROCM_ML5_TP2_EMBED": "flydsl",
    }
    for key in sorted(added):
        assert getattr(envs, key) in (False, 0, "off"), key
        with patch.dict(os.environ, {key: options.get(key, "1")}):
            assert envs.environment_variables[key]() not in (False, 0, "off"), key
    print("Default-off envs", sorted(added))
    assert not any(
        k.endswith(
            (
                ".dense_mixed",
                ".dense_screen",
                ".certified_head_strix",
                ".gfx950_certified_head",
                ".gfx950_certified_head_fly",
                ".rdna_w4a16",
                ".compact_fly",
                ".gfx950_c1_meta",
                ".inductor_pins",
                ".gfx950_op2_up",
                ".gfx950_op2_up_fly",
                ".gfx950_window_conv",
                ".gfx950_window_conv_fly",
                ".gfx950_attn_region_fly",
                ".gfx950_token_mqa_fly",
                ".gfx950_route_glue_fly",
                ".gfx950_dense_prefetch",
            )
        )
        for k in sys.modules
        if k.startswith("vllm.")
    )
    check_profiles(root)


def check_profiles(root):
    import torch
    import yaml

    from vllm import envs
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.config.speculative import SpeculativeConfig
    from vllm.entrypoints.common.cli_args import (
        FlexibleArgumentParser,
        make_arg_parser,
        validate_parsed_serve_args,
    )
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.layers.quantization.base_config import resolve_quant_method
    from vllm.model_executor.layers.quantization.online import fp8
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.models.mistral.mistral_large5.amd import dense_policy as policy
    from vllm.models.mistral.mistral_large5.amd import dense_screen as ds
    from vllm.models.mistral.mistral_large5.amd import model
    from vllm.models.mistral.mistral_large5.amd.mxfp4_routed_experts import (
        MistralLarge5RocmQuantConfig,
    )
    from vllm.platforms import current_platform

    parser = make_arg_parser(FlexibleArgumentParser(prog="vllm serve"))
    os.environ["VLLM_RELOAD_MODE"] = "layerwise"
    envs.disable_envs_cache()
    for path in sorted((root / "profiles").glob("*.yaml")):
        args = parser.parse_args(["/model", *parser.load_config_file(str(path))])
        validate_parsed_serve_args(args)
        data = yaml.safe_load(path.read_text())
        assert args.tensor_parallel_size == data["tensor-parallel-size"]
        if path.name not in ("c64-i4.yaml", "c64-i16.yaml"):
            assert args.prefill_schedule_interval == 1
        print("CLI", path.name)
        extra = data.get("additional-config", {})
        if "ml5_dense" not in extra:
            assert "quantization-config" not in data
            continue
        opts = extra["ml5_dense"]
        gpu = opts["gpu"]
        tp = data["tensor-parallel-size"]
        args = QuantizationConfigArgs(**data["quantization-config"])
        native = MistralLarge5RocmQuantConfig(True, ["*lm_head", "*.wqkv_gate"])
        native.packed_modules_mapping = (
            model.MistralLarge5ForCausalLM.packed_modules_mapping
        )
        native.online_quantization_config = ds.OnlineQuantizationConfig(args)
        draft = data["speculative-config"]
        cfg = NS(
            model_config=NS(
                dtype=torch.bfloat16,
                head_dtype=torch.float32,
                hf_text_config=NS(
                    hybrid_layer_pattern=policy.PATTERN, tie_word_embeddings=False
                ),
            ),
            parallel_config=NS(tensor_parallel_size=tp, pipeline_parallel_size=1),
            cache_config=NS(cache_dtype=data["kv-cache-dtype"]),
            speculative_config=NS(
                num_speculative_tokens=draft["num_speculative_tokens"],
                draft_lm_head_quantization=SpeculativeConfig._parse_draft_lm_head_quantization(
                    draft["draft_lm_head_quantization"]
                ),
            ),
            num_speculative_tokens=draft["num_speculative_tokens"],
            quant_config=native,
            additional_config=extra,
            lora_config=None,
        )
        net = torch.nn.Module()
        with (
            patch.object(fp8, "get_current_vllm_config", return_value=cfg),
            patch.object(ds, "get_current_vllm_config", return_value=cfg),
            patch("vllm.config.get_current_vllm_config", return_value=cfg),
            patch.object(current_platform, "verify_quantization"),
            patch.object(ds, "GFX950", gpu == "gfx950"),
            patch.object(ds, "GFX1151", gpu == "gfx1151"),
            patch.object(ds, "GFX1201", gpu == "gfx1201"),
        ):
            packed = ds.configure(cfg, opts)
            mixed = opts["tier"] == policy.MX4
            assert len(packed.expected) == (41 if mixed else 20)
            if not mixed:
                assert {
                    int(n.split(".")[3]) for n in packed.expected if n != policy.HEAD
                } == LATE
            for name in packed.expected:
                cls = ParallelLMHead if name == policy.HEAD else LinearBase
                layer = object.__new__(cls)
                torch.nn.Module.__init__(layer)
                layer.quant_method = resolve_quant_method(native, layer, name)
                layer.tp_size = tp
                layer.org_vocab_size = 262144
                layer.weight = torch.nn.Parameter(
                    torch.empty(
                        packed.shard(name), device="meta", dtype=torch.bfloat16
                    ),
                    requires_grad=False,
                )
                parent = net
                parts = name.removeprefix("language_model.").split(".")
                for part in parts[:-1]:
                    if not hasattr(parent, part):
                        parent.add_module(part, torch.nn.Module())
                    parent = getattr(parent, part)
                parent.add_module(parts[-1], layer)
            ds.check_modules(net, packed)
            assert net.lm_head.quant_method.stage_head
            if mixed:
                x = torch.empty((4, 3072), dtype=torch.bfloat16, device="meta")
                w = torch.empty((12288 // tp, 1536), dtype=torch.uint8, device="meta")
                scale = w.new_empty((12288 // tp, 96))
                y = torch.ops.vllm.rdna_mx4_w4a16(x, w, scale, 16.0)
                assert y.shape == (4, 12288 // tp)
                assert hasattr(torch.ops.vllm, "ml5_rdna_mx4_gdp_pair")
                assert hasattr(torch.ops.vllm, "ml5_rdna_mx8_w8a16")
            if gpu == "gfx1151":
                from vllm.model_executor.layers import lossless_pack
                from vllm.model_executor.model_loader.weight_utils import (
                    finalize_model_weights,
                )
                from vllm.models.mistral.mistral_large5.amd import certified_head_strix

                events = []
                with (
                    patch.dict(
                        os.environ,
                        VLLM_ROCM_LOSSLESS_PACK="1",
                        VLLM_ROCM_ML5_GFX1151_CERTIFIED_HEAD="1",
                    ),
                    patch.object(
                        lossless_pack,
                        "pack_model",
                        lambda mod, log=events: log.append("pack"),
                    ),
                    patch.object(torch.accelerator, "empty_cache"),
                    patch.object(certified_head_strix, "register_mx8", events.append),
                ):
                    envs.disable_envs_cache()
                    finalize_model_weights(net)
                assert events == ["pack", net.lm_head]
            if gpu == "gfx950":
                from vllm.models.mistral.mistral_large5.amd.gdp import (
                    MistralGDPAttention,
                )

                proj = net.get_submodule("model.layers.16.self_attn.wqkv_gate")
                m = proj.quant_method
                assert m.gdp_pair and not net.lm_head.quant_method.gdp_pair
                layer = NS(
                    fuse_gdp_projections=False,
                    tp_size=1,
                    wqkv_gate=proj,
                    w_decay_beta=NS(weight="decay"),
                    q_dim=1,
                    k_dim=1,
                    v_dim=1,
                    output_dim=1,
                )
                x = torch.zeros(1, 4)
                layer.fuse_gfx1201_prefill = False
                layer.prefix = "layer"
                layer.o_norm = lambda out, gate: out + gate
                layer.o_proj = lambda out: (out, None)
                with (
                    patch.object(m, "apply_gdp_pair", return_value=(x, "ok")) as pair,
                    patch.object(
                        torch.ops.vllm,
                        "mistral_large5_amd_gdp_attention",
                        side_effect=lambda q, d, out, **kw: out.zero_(),
                    ) as core,
                ):
                    MistralGDPAttention.forward(layer, None, x)
                    assert core.call_args.args[1] == "ok"
                    pair.assert_called_once_with(proj, x, "decay")
            if gpu == "gfx1201":
                from vllm.models.mistral.mistral_large5.amd import gfx1201_mx8

                assert isinstance(net.lm_head.quant_method, gfx1201_mx8.PackedHead)
                for rank in (0, 1):
                    _, rows = gfx1201_mx8.load_draft_vocab(
                        str(root / extra["gfx1201_draft_vocab"]),
                        262144,
                        rank,
                        expected_sha256=gfx1201_mx8.DRAFT_VOCAB_SHA256,
                    )
                    assert len(rows) == 32768
            print(path.name, gpu, len(packed.expected), type(packed).__name__)
        check_platform(gpu, extra)

    check_mi_profiles(root, parser)


@contextmanager
def mi_fixture():
    import torch

    from vllm.models.mistral.mistral_large5.amd import moe

    model = NS(
        hidden_size=3072,
        moe_latent_size=768,
        n_routed_experts=512,
        num_experts_per_tok=10,
        moe_intermediate_size=4096,
        n_shared_experts=1,
        activation_tanh_clamp_scale=16.0,
        num_residual_streams=3,
        rms_norm_eps=1e-5,
    )
    p = NS(
        tensor_parallel_size=1,
        world_size_across_dp=1,
        data_parallel_size=1,
        prefill_context_parallel_size=1,
        enable_expert_parallel=False,
        use_ubatching=False,
        disable_custom_all_reduce=False,
    )
    cfg = NS(
        parallel_config=p,
        quant_config=None,
        model_config=NS(dtype=torch.bfloat16),
        compilation_config=NS(static_forward_context={}),
    )
    # Exercise the actual overlap selection without allocating experts or streams.
    with (
        patch.object(moe.rdna_decode, "GFX950", True),
        patch.multiple(
            moe,
            **{
                name: torch.nn.Identity
                for name in (
                    "WideResidualReadout",
                    "RMSNorm",
                    "GateLinear",
                    "ReplicatedLinear",
                    "ClampedReLU2FeedForward",
                )
            },
        ),
        patch.object(
            moe,
            "FusedMoEFactory",
            return_value=NS(moe_config=NS(skip_final_all_reduce=True)),
        ),
        patch.object(moe, "aux_stream", return_value=None),
        patch.object(torch.cuda, "Event", return_value=None),
    ):
        yield model, cfg


def check_mi_profiles(root, parser):
    import yaml

    from vllm import envs
    from vllm.models.mistral.mistral_large5.amd import moe
    from vllm.v1.engine.core import EngineCore

    def exports(name):
        lines = (root / "profiles" / name).read_text().splitlines()
        return dict(
            line[7:].split("=", 1) for line in lines if line.startswith("export ")
        )

    for n, profile, config in (
        (8, "gfx950-tp1-c8.env", "c8-pf6.yaml"),
        (16, "gfx950-tp1-c16.env", "c16-pf6.yaml"),
        (64, "o128.env", "c64-i4.yaml"),
    ):
        data = yaml.safe_load((root / "profiles" / config).read_text())
        assert data["tensor-parallel-size"] == 1
        assert data["speculative-config"]["num_speculative_tokens"] == (
            1 if n == 64 else 3
        )
        assert data.get("prefill-schedule-interval", 1) == (4 if n == 64 else 1)
        assert "scheduler-cls" not in data
        capture = data["compilation-config"]["decode_cudagraph_capture_request_sizes"]
        assert max(capture) == n
        with patch.dict(os.environ, exports("pf6/" + profile)):
            assert envs.VLLM_ROCM_ML5_GFX950_GDP_PREFILL
            assert (n != 8) == envs.VLLM_ROCM_ML5_OVERLAP_64
            assert (n == 64) == envs.VLLM_ROCM_ML5_OVERLAP_128
            assert not envs.VLLM_ROCM_ML5_TP1_ROUTE_UP
    for name in ("locked-plain.env", "locked-c64.env"):
        with patch.dict(os.environ, exports(name)):
            assert not envs.VLLM_ROCM_ML5_GFX950_GDP_PREFILL
    print("PF6 TP1 c8, c16, c64 and locked controls passed")

    with (
        patch.dict(os.environ, exports("locked-c64.env")),
        mi_fixture() as (model, cfg),
    ):
        assert not envs.VLLM_ROCM_ML5_OVERLAP_128
        for interval in (4, 16):
            path = root / "profiles" / f"c64-i{interval}.yaml"
            args = parser.parse_args(["/model", *parser.load_config_file(str(path))])
            assert args.prefill_schedule_interval == interval
            assert args.tensor_parallel_size == 1
            core = NS(prefill_schedule_interval=args.prefill_schedule_interval)
            admitted = []
            for step in range(33):
                core.num_executed_steps = step
                if not EngineCore._should_throttle_prefills(core):
                    admitted.append(step)
            assert admitted == list(range(0, 33, interval))
            cfg.speculative_config = NS(
                **yaml.safe_load(path.read_text())["speculative-config"]
            )
            assert cfg.speculative_config.method == "mtp"
            assert cfg.speculative_config.num_speculative_tokens == 1
            for enabled, depth, expected in ((0, 1, 64), (1, 1, 128), (1, 3, 64)):
                cfg.num_scheduled_spec_tokens = depth
                with patch.dict(os.environ, VLLM_ROCM_ML5_OVERLAP_128=str(enabled)):
                    layer = moe.MistralLatentMoE(
                        vllm_config=cfg,
                        config=model,
                        prefix=f"test{interval}_{enabled}_{depth}",
                    )
                    assert layer.overlap_max_rows == expected
    print("A5 c64 O128 gating and admission steps at intervals 4 and 16 passed")

    for size in (16, 64):
        check_tp1_candidate(root, parser, size)

    data = yaml.safe_load((root / "profiles/tp2-8k.yaml").read_text())
    with (
        patch.dict(os.environ, exports("gfx950-tp2-8k-det.env")),
        mi_fixture() as (model, cfg),
    ):
        check_tp2_overlap(data, model, cfg)


def check_tp1_candidate(root, parser, size):
    import yaml

    from vllm import envs
    from vllm.config.scheduler import SchedulerConfig
    from vllm.models.mistral.mistral_large5.amd import moe
    from vllm.v1.core.sched.bounded_admission import BoundedAdmissionScheduler

    profile = root / "profiles/gfx950-tp1-candidate.env"
    raw = subprocess.check_output(
        ["bash", "-euc", 'source "$0" "$1"; env -0', str(profile), f"c{size}"],
        env={"PATH": os.environ["PATH"]},
        text=True,
    )
    exports = dict(pair.split("=", 1) for pair in raw.split("\0") if pair)
    path = Path(exports["NC48_TP1_CONFIG"])
    assert path == root / f"profiles/c{size}-dynamic.yaml"
    args = parser.parse_args(["/model", *parser.load_config_file(str(path))])
    assert SchedulerConfig.get_scheduler_cls(args) is BoundedAdmissionScheduler
    assert args.prefill_schedule_interval == args.tensor_parallel_size == 1
    assert not args.enable_prefix_caching and args.kv_cache_memory_bytes == 206158430208
    assert args.max_num_batched_tokens == 16384
    data = yaml.safe_load(path.read_text())
    capture = data["compilation-config"]["decode_cudagraph_capture_request_sizes"]
    assert capture == [1, 2, *range(4, size + 1, 4)]
    with patch.dict(os.environ, exports), mi_fixture() as (model, cfg):
        cfg.speculative_config = NS(**data["speculative-config"])
        depth = cfg.speculative_config.num_speculative_tokens
        cfg.num_scheduled_spec_tokens = depth
        assert depth == (1 if size == 64 else 3)
        assert cfg.speculative_config.draft_lm_head_quantization == "fp8"
        assert (size == 64) == envs.VLLM_ROCM_ML5_MTP1_WARMUP_64
        assert envs.VLLM_ROCM_ML5_OVERLAP_64 and envs.VLLM_ROCM_ML5_OVERLAP_128
        assert envs.VLLM_ROCM_ML5_GFX950_GDP_PREFILL
        assert envs.VLLM_ROCM_ML5_PIN_INDUCTOR_CONFIGS
        assert envs.VLLM_ROCM_ML5_W1_ACT and envs.VLLM_ROCM_ML5_SUM_NORM
        assert envs.VLLM_ROCM_ML5_BF16_M128 and envs.VLLM_ROCM_ML5_GDP_CONV_WINDOW
        assert envs.VLLM_ROCM_ML5_WINDOW_CONV == "flydsl"
        assert not envs.VLLM_MISTRAL_MTP_SUFFIX_ASSIST
        layer = moe.MistralLatentMoE(vllm_config=cfg, config=model, prefix="candidate")
        assert layer.overlap_max_rows == (128 if size == 64 else 64)
    print(f"TP1 c{size} candidate MTP{depth}, dynamic admission and switches passed")


def check_tp2_overlap(data, model, cfg):
    from vllm.models.mistral.mistral_large5.amd import gfx950_tp2_overlap as overlap
    from vllm.models.mistral.mistral_large5.amd import moe
    from vllm.models.mistral.mistral_large5.amd.gfx950_draft_window import draft_class

    p = cfg.parallel_config
    p.tensor_parallel_size = p.world_size_across_dp = data["tensor-parallel-size"]
    cfg.cache_config = NS(cache_dtype=data["kv-cache-dtype"])
    cfg.speculative_config = NS(**data["speculative-config"])
    cfg.compilation_config = NS(**data["compilation-config"])
    assert data["max-num-batched-tokens"] == 16384

    def selected():
        # Check the actual layer choices, including MTP's TP1 route-up selector.
        cfg.compilation_config.static_forward_context = {}
        target = moe.MistralLatentMoE(vllm_config=cfg, config=model, prefix="target")
        draft = draft_class(cfg, shortcut=True)(
            vllm_config=cfg, config=model, prefix="draft", uses_wide_residual=False
        )
        assert target.overlap
        if target.tp2_shared:
            assert target.prefill_overlap
        assert not draft.tp2_shared and not draft.prefill_overlap
        assert not target.norm_in_route and not draft.norm_in_route
        if draft.overlap:
            assert draft.overlap_max_rows == 4
        active = target.tp2_shared, draft.overlap
        assert active == tuple(
            overlap.eligible(cfg, model, wide) for wide in (True, False)
        )
        return active

    with patch.object(overlap, "FUSED_WIDE", True):
        assert selected() == (False, False)
        for target, draft in ((1, 0), (0, 1), (1, 1)):
            os.environ["VLLM_ROCM_ML5_TP2_SHARED_OVERLAP"] = str(target)
            os.environ["VLLM_ROCM_ML5_TP2_DRAFT_OVERLAP"] = str(draft)
            assert selected() == (bool(target), bool(draft))
        with patch.object(cfg.compilation_config, "inductor_compile_config", {}):
            assert selected() == (False, False)
        for key, val in (
            ("VLLM_ROCM_ML5_PREFILL_OVERLAP", "0"),
            ("VLLM_ROCM_GFX950_LARGE_AR", "0"),
            ("VLLM_TRITON_FORCE_FIRST_CONFIG", "0"),
            ("VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE", "1"),
            ("VLLM_MISTRAL_MTP_SUFFIX_CONSENSUS", "1"),
            ("VLLM_MISTRAL_MTP_SUFFIX_ASSIST", "1"),
        ):
            with patch.dict(os.environ, {key: val}):
                assert selected() == (False, False), key
        with patch.dict(
            os.environ,
            VLLM_MISTRAL_MTP_SUFFIX_CONSENSUS="1",
            VLLM_ROCM_ML5_TP2_ASSIST="1",
        ):
            assert selected() == (True, True)
    print("A6 target, draft, combined 8K and short-profile exclusion passed")


def check_platform(gpu, extra):
    if gpu == "gfx1151":
        from vllm.models.mistral.mistral_large5.amd import rdna_gdp
        from vllm.models.mistral.mistral_large5.amd.dense_mx8 import load_projection

        assert callable(load_projection())
        widths = (1, 4, 5, 6, 48, 49, 2047, 2048, 8192)
        off = list(map(rdna_gdp.gdp_backend, widths))
        with patch.dict(os.environ, VLLM_ROCM_ML5_MX8_WIDE_GDP="1"):
            on = list(map(rdna_gdp.gdp_backend, widths))
        assert off[:5] == on[:5] and off[5:] == ["triton_packed_wmma"] * 4
        assert on[5:] == ["wide_fused"] * 2 + ["wide_expand"] * 2
    elif gpu == "gfx1201":
        import torch
        from m4.worker import Worker

        from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

        assert Worker
        cfg = NS(
            additional_config=dict(extra, gfx1201_compact_proposals="triton"),
            parallel_config=NS(tensor_parallel_size=2, prefill_context_parallel_size=1),
            speculative_config=NS(draft_sample_method="probabilistic"),
        )
        obj = object.__new__(MTPSpeculator)
        obj.vllm_config = cfg
        obj.model = NS(
            draft_vocab_ids=torch.arange(65536),
            logits_processor=NS(head_dtype=torch.bfloat16),
        )
        obj.num_speculative_steps = 3
        obj.vocab_size = 262144
        obj.max_num_reqs = 2
        obj.speculative_config = NS(
            rejection_sample_method="standard", draft_sample_method="probabilistic"
        )
        obj.use_fp64_gumbel = obj.use_acceptance_estimator = False
        obj.draft_watermarker = None
        assert obj.draft_logits_spec(cfg) == (torch.bfloat16, -float("inf"))
        obj._init_draft_logits(None)
        assert obj.draft_logits.values.shape == (2, 3, 65536)
    else:
        from vllm.models.mistral.mistral_large5.amd import (
            gfx950_draft_window,
            gfx950_tp2_overlap,
        )
        from vllm.v1.core.sched.bounded_admission import BoundedAdmissionScheduler
        from vllm.v1.worker.gpu.spec_decode.mtp import config

        assert BoundedAdmissionScheduler
        spec = NS(
            use_multi_module_mtp=lambda: False,
            num_speculative_tokens=3,
            draft_model_config=NS(hf_config=NS(model_type="mistral_large5_mtp")),
        )
        with (
            patch.dict(os.environ, VLLM_MISTRAL_MTP_SUFFIX_CONSENSUS="1"),
            patch.object(config, "current_platform", NS(is_rocm=lambda: True)),
            patch.dict(
                sys.modules, {"vllm.platforms.rocm": NS(on_gfx950=lambda: True)}
            ),
        ):
            choose = config.MTPSpeculatorConfig.specialize
            assert choose(spec) is config._ConsensusMTPSpeculatorConfig
            os.environ["NC_A7_SKIP"] = "1"
            assert choose(spec) is config._SkipConsensusConfig
        assert (
            gfx950_draft_window.draft_class(
                NS(parallel_config=None, speculative_config=None), True
            )
            is gfx950_draft_window.MistralLatentMoE
        )
        assert not any(
            gfx950_tp2_overlap.eligible(None, None, w) for w in (True, False)
        )

        def tp(n, depth=3, world=None):
            return NS(
                parallel_config=NS(
                    world_size_across_dp=world or n,
                    tensor_parallel_size=n,
                    prefill_context_parallel_size=1,
                    decode_context_parallel_size=1,
                    use_ubatching=False,
                ),
                speculative_config=NS(
                    method="mtp",
                    num_speculative_tokens=depth,
                    enable_adaptive_verification=False,
                ),
            )

        with patch.object(gfx950_draft_window.rdna_decode, "GFX950", True):
            one_graph = gfx950_draft_window.one_graph
            assert not one_graph(tp(1)) and not one_graph(tp(2))
            with patch.dict(os.environ, VLLM_ROCM_ML5_C1_WINDOW="1"):
                assert one_graph(tp(1)) and one_graph(tp(2))
                assert not (one_graph(tp(1, 1)) or one_graph(tp(4)))
                assert not one_graph(tp(1, world=2))


def main():
    if not __debug__:
        raise RuntimeError("This test needs Python assertions")
    root = Path(__file__).resolve().parents[1]
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("VLLM_", "NC_A7_", "NC48_", "A4_", "PYTHONPATH"))
    }
    env.update(
        HIP_VISIBLE_DEVICES="",
        CUDA_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
        VLLM_TARGET_DEVICE="cpu",
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        env["VLLM_CACHE_ROOT"] = str(temp / "cache")
        with subprocess.Popen(
            ["git", "archive", REF, "vllm"], cwd=root, stdout=subprocess.PIPE
        ) as archive:
            subprocess.run(["tar", "-xC", tmp], stdin=archive.stdout, check=True)
            assert archive.wait() == 0
        for name in (
            "model_executor/layers/quantization/online/base.py",
            "model_executor/layers/quantization/online/mxfp8.py",
            "models/mistral/mistral_large5/amd/rdna_decode.py",
            "v1/engine/core.py",
            "v1/core/sched/async_scheduler.py",
        ):
            assert (temp / "vllm" / name).read_bytes() == (
                root / "vllm" / name
            ).read_bytes(), name
        # Pin the opt-in scheduler fix that leaves fresh one-token prompts unpadded.
        scheduler = root / "vllm/v1/core/sched/scheduler.py"
        blob = subprocess.check_output(["git", "hash-object", scheduler], text=True)
        assert blob.strip() == "b8f2175561904105408d79a96dd552a549763aca"
        # Pin PF6 + XOP1 + scan helpers. With the helpers off the ISA is unchanged.
        pf6 = root / "vllm/models/mistral/mistral_large5/amd/gfx950_gdp_fused.py"
        blob = subprocess.check_output(["git", "hash-object", str(pf6)], text=True)
        assert blob.strip() == "aca4e4b6fe7a54c5153554642aff01a3f58f1695"
        for tree, name in [(temp, "release"), (root, "trunk")]:
            subprocess.run(
                [sys.executable, "-B", __file__, tree, temp / name],
                cwd=temp,
                env=env,
                check=True,
            )
        for ext in (".json", ""):
            orig = (temp / ("release" + ext)).read_bytes()
            assert orig == (temp / ("trunk" + ext)).read_bytes(), ext
            print(
                "Identical",
                len(orig),
                "bytes",
                "dispatch trace" if ext else "CPU outputs",
            )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        child(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[2]).name != "release")
    else:
        main()
