# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline CPU differential against a fresh export of the pinned release."""

import json
import os
import site
import subprocess
import sys
import tempfile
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
    from vllm.model_executor.kernels import linear
    from vllm.model_executor.layers import logits_processor as lp
    from vllm.models.mistral.mistral_large5.amd import gdp, mlp, model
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

    if hasattr(gdp.MistralGDPAttention, "project_gdp"):
        Attention.project_gdp = gdp.MistralGDPAttention.project_gdp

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
    with patch.object(torch.ops.vllm, "mistral_large5_amd_gdp_attention", core):
        for m in (1, 2, 3, 4, 5, 16, 32, 48, 49, 128, 512, 2048, 8192):
            x = (torch.arange(m * 8).view(m, 8) % 23 - 11).to(torch.bfloat16) / 16
            save(gdp.MistralGDPAttention.forward(Attention(), None, x))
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
    for key in sorted(added):
        assert getattr(envs, key) in (False, 0, "off"), key
        value = "flydsl" if key == "VLLM_ROCM_GFX1201_CERTIFIED_HEAD" else "1"
        with patch.dict(os.environ, {key: value}):
            assert envs.environment_variables[key]() not in (False, 0, "off"), key
    print("Default-off envs", sorted(added))
    assert not any(
        k.endswith(
            (
                ".dense_mixed",
                ".dense_screen",
                ".certified_head_strix",
                ".gfx1201_certified",
                ".gfx1201_certified_fly",
                ".rdna_w4a16",
                ".compact_fly",
            )
        )
        for k in sys.modules
        if k.startswith("vllm.")
    )
    check_profiles(root)
    check_certification(root)


def check_certification(root):
    import runpy
    import unittest

    import torch

    from vllm import envs
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.lossless_pack import gfx1201_head
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
    from vllm.models.mistral.mistral_large5.amd import gfx1201_certified as cert

    # The verified release pack must exist before certification can register.
    model = torch.nn.Linear(1, 1)
    events = []
    verified = set()
    with (
        patch.dict(os.environ, VLLM_ROCM_GFX1201_PACKED_HEAD="1"),
        patch.object(gfx1201_head, "pack_target_head", lambda m: events.append("pack")),
        patch.object(gfx1201_head, "_is_target_head_module", return_value=True),
        patch.object(gfx1201_head, "_lookup", return_value=NS(verified=verified)),
        patch.object(cert, "register", lambda m: events.append("cert")),
    ):
        envs.disable_envs_cache()
        verified.update(range(1, 5))
        finalize_model_weights(model)
        assert events == ["pack"]
        os.environ["VLLM_ROCM_GFX1201_CERTIFIED_HEAD"] = "flydsl"
        verified.remove(4)
        finalize_model_weights(model)
        assert events == ["pack", "pack"]
        verified.add(4)
        finalize_model_weights(model)
        assert events == ["pack", "pack", "pack", "cert"]

    # Unregistered and declined certificates must preserve online FP32 logits.
    x = torch.zeros((4, 8), dtype=torch.bfloat16)
    expected = torch.ones((4, 19), dtype=torch.float32)
    packed = NS(fp32_logits=True, apply=lambda *args, **kwargs: expected)
    head = NS(quant_method=packed)
    proc = NS(head_dtype=torch.float32)
    assert LogitsProcessor._apply_head(proc, head, x, None) is expected
    head._gfx1201_certified = NS(dispatch=lambda *_: None)
    assert LogitsProcessor._apply_head(proc, head, x, None) is expected
    winner = torch.zeros_like(expected)
    head._gfx1201_certified = NS(dispatch=lambda *_: winner)
    assert LogitsProcessor._apply_head(proc, head, x, None) is winner

    path = root / "tests/models/mistral/test_gfx1201_certified.py"
    case = runpy.run_path(str(path))["Certificate"]
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(case)
    assert unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()
    print("A3 verified pack registration and online head isolation passed")


def check_admission():
    from queue import Queue

    from r97_recipe import prepare

    from m4 import admission
    from vllm.config.scheduler import SchedulerConfig
    from vllm.entrypoints.common.cli_args import (
        FlexibleArgumentParser,
        make_arg_parser,
    )
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    with patch.dict(
        os.environ, VLLM_ROCM_GFX1201_CERTIFIED_HEAD="flydsl", A4_OVERLAP="both"
    ):
        recipe, env, cmd = prepare()
    assert recipe["candidate"] == "r97-trunk"
    assert recipe["release"] == REF
    assert cmd[4:] == [
        "serve",
        recipe["model"],
        "--config",
        "profiles/released-burst.yaml",
        "--no-enable-prefix-caching",
    ]
    assert env["VLLM_ROCM_GFX1201_CERTIFIED_HEAD"] == env["A4_OVERLAP"] == "off"
    assert (
        env["GPU_MAX_HW_QUEUES"] == "1" and env["VLLM_ROCM_GFX1201_PACKED_HEAD"] == "0"
    )
    # The parent parser processes --config before dispatch to serve.
    # Calling the serve parser directly hides the RC1 prefix-cache bug.
    parser = FlexibleArgumentParser(prog="vllm")
    subs = parser.add_subparsers(dest="subparser")
    make_arg_parser(subs.add_parser("serve"))
    argv = cmd[4:]
    argv[3] = str(Path(__file__).resolve().parents[1] / argv[3])
    args = parser.parse_args(argv.copy())
    gather = parser.parse_args([*argv, "--scheduler-cls", "m4.admission.Gather"])
    assert gather.scheduler_cls == "m4.admission.Gather"
    assert gather.compilation_config.inductor_compile_config["deterministic"] is True
    assert args.scheduler_cls == "m4.admission.Burst"
    assert args.max_num_seqs == 16 and args.max_model_len == 10240
    assert args.tensor_parallel_size == 2 and args.enable_prefix_caching is False
    assert (
        args.max_num_batched_tokens == 4096 and args.kv_cache_memory_bytes == 1006632960
    )
    assert not args.quantization_config and not args.quantization
    assert args.compilation_config.decode_cudagraph_capture_request_sizes == list(
        range(1, 17)
    )
    assert args.speculative_config["num_speculative_tokens"] == 2
    assert args.additional_config == {"gfx1201_draft_vocab": "profiles/vocab65536.json"}
    assert not args.middleware
    cfg = NS(scheduler_cls=None, async_scheduling=True)
    assert SchedulerConfig.get_scheduler_cls(cfg) is AsyncScheduler
    for cls in (admission.Burst, admission.Gather):
        cfg.scheduler_cls = f"m4.admission.{cls.__name__}"
        assert SchedulerConfig.get_scheduler_cls(cfg) is cls

    def enqueue(sched, req):
        sched.requests[req] = req

    with (
        patch.object(AsyncScheduler, "add_request", enqueue),
        patch.object(admission, "time") as clock,
        patch.object(admission, "_input_queue", return_value=None),
    ):
        for cls in (admission.Burst, admission.Gather):
            sched = object.__new__(cls)
            sched.requests = {}
            clock.sleep.reset_mock()
            sched.add_request("first")
            sched.add_request("second")
            del sched.requests["first"]
            sched.add_request("refill")
            clock.sleep.assert_called_once_with(0.012)
            sched.requests.clear()
            sched.add_request("new burst")
            assert clock.sleep.call_count == 2

    class Engine:
        def __init__(self):
            self.input_queue = Queue()

        def submit(self, sched):
            sched.add_request("first")

    for busy in (False, True):
        engine = Engine()
        sched = object.__new__(admission.Gather)
        sched.requests = {}
        with (
            patch.object(AsyncScheduler, "add_request", enqueue),
            patch.object(admission, "time") as clock,
        ):
            clock.monotonic.side_effect = [i * 0.0005 for i in range(84)]
            if busy:
                clock.sleep.side_effect = lambda delay, q=engine.input_queue: q.put(1)
            engine.submit(sched)
            assert sched._queue is engine.input_queue
            assert sched.held[0] == (0.040 if busy else 0.005)
    print("Burst idle/refill, Gather quiet, deadline, fallback and RC pins passed")


def check_profiles(root):
    import torch
    import yaml

    from vllm import envs
    from vllm.config import CompilationConfig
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
    check_admission()
    for path in sorted((root / "profiles").glob("*.yaml")):
        args = parser.parse_args(["/model", *parser.load_config_file(str(path))])
        validate_parsed_serve_args(args)
        data = yaml.safe_load(path.read_text())
        assert args.tensor_parallel_size == data["tensor-parallel-size"]
        assert args.compilation_config.inductor_compile_config["deterministic"] is True
        # Exercise the accelerator defaults without probing a device.
        with (
            patch.object(current_platform, "is_cpu", return_value=False),
            patch.object(
                current_platform, "get_compile_backend", return_value="inductor"
            ),
        ):
            cc = CompilationConfig(**data["compilation-config"])
        assert cc.backend == "inductor" and cc.inductor_compile_config["deterministic"]
        assert cc.inductor_compile_config["benchmark_combo_kernel"] is False
        print("CLI", path.name, "deterministic Inductor")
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
            scheduler_config=NS(
                max_num_seqs=data["max-num-seqs"],
                max_num_batched_tokens=data["max-num-batched-tokens"],
            ),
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
                from check_mx4_warmup import check_mx4_warmup
                from check_r97_startup import check_head

                check_mx4_warmup(net, packed)
                method = net.lm_head.quant_method
                with patch.object(method, "shape", (8, 32)):
                    check_head(method, True, cfg.num_speculative_tokens)
                assert packed.warmup_rows == (
                    data["max-num-seqs"] * (1 + draft["num_speculative_tokens"]),
                    128,
                    data["max-num-batched-tokens"],
                )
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
                with patch.object(m, "apply_gdp_pair", return_value=(x, "ok")) as pair:
                    assert MistralGDPAttention.project_gdp(layer, x)[2] == "ok"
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
        from vllm.v1.core.sched.bounded_admission import BoundedAdmissionScheduler

        from vllm.models.mistral.mistral_large5.amd import (
            gfx950_draft_window,
            gfx950_tp2_overlap,
        )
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
            "v1/core/sched/scheduler.py",
            "v1/core/sched/async_scheduler.py",
        ):
            assert (temp / "vllm" / name).read_bytes() == (
                root / "vllm" / name
            ).read_bytes(), name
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
