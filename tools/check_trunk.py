# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline CPU differential against a fresh export of the pinned release."""

import ast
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
    from vllm.models.mistral.mistral_large5.amd import gdp, mlp, model, moe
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
    # Exercise the unchanged torch router across both sides of the batch
    # threshold, including tied scores at rank ten and padded requests.
    logits = (torch.arange(64 * 512).reshape(64, 512) % 19 - 9).float()
    for rows in range(1, 65):
        weights, ids = moe.sigmoid_bias_routing(
            None,
            logits[:rows],
            10,
            True,
            router_biases=torch.zeros(512),
            routed_scale=3.16,
            bias_space="score",
            is_padding=torch.arange(rows) % 7 == 6,
        )
        save(weights)
        save(ids)
    from vllm.model_executor.layers import lossless_pack
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    with (
        patch.dict(os.environ, VLLM_ROCM_LOSSLESS_PACK="1"),
        patch.object(lossless_pack, "pack_model", lambda mod: log.append("pack")),
    ):
        envs.disable_envs_cache()
        finalize_model_weights(torch.nn.Module())
    assert log[-1] == "pack"
    mqa = sparse_trace(False)
    result.with_suffix(".mqa").write_text(json.dumps(mqa))
    assert not any(k.endswith(".sparse_mqa_decode_gfx1151") for k in sys.modules)
    if trunk:
        twin = sparse_trace(True)
        assert [e[1] for e in twin] == [e[1] for e in mqa]
        print("OP3 FP8 and BF16 M1-4, fallback M5/M8 and unsplit passed")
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
        with patch.dict(os.environ, {key: "flydsl" if key.endswith("_SCAN") else "1"}):
            assert envs.environment_variables[key]() not in (False, 0, "off"), key
    print("Default-off envs", sorted(added))
    assert not any(
        k.endswith(
            (
                ".dense_mixed",
                ".dense_screen",
                ".certified_head_strix",
                ".rdna_w4a16",
                ".rdna_mx4_wide",
                ".rdna_int4_wmma_gfx1151",
                ".rdna_mxfp4_packed_scales_gfx1151",
                ".compact_fly",
            )
        )
        for k in sys.modules
        if k.startswith("vllm.")
    )
    check_profiles(root)


def sparse_trace(enabled):
    """Compare real layer selection and launch geometry with CPU launch recorders."""
    from contextlib import ExitStack

    import torch

    from vllm.models.mistral.mistral_large5.amd import sparse_mqa as mqa
    from vllm.models.mistral.mistral_large5.amd import sparse_mqa_triton as base

    trace = []

    class Recorder:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def launch(*args, **options):
                trace.append([self.name, grid, options])

            return launch

    with ExitStack() as ctx:

        def stub(mod, attr, value):
            ctx.enter_context(patch.object(mod, attr, value))

        ctx.enter_context(
            patch.dict(
                sys.modules, {"vllm.platforms.rocm": NS(on_gfx950=lambda: False)}
            )
        )
        stub(mqa, "GFX1151", True)
        stub(mqa, "verify_device", lambda: None)
        stub(
            mqa,
            "get_current_vllm_config",
            lambda: NS(model_config=NS(hf_text_config=NS())),
        )
        stub(base, "GFX1151", True)
        stub(base, "is_rdna", lambda: True)
        stub(base, "num_compute_units", lambda index: 40)
        stub(base, "_sparse_mqa", Recorder("release"))
        stub(base, "_merge_splits", Recorder("merge"))
        if enabled:
            ctx.enter_context(
                patch.dict(os.environ, VLLM_MISTRAL_GFX1151_MQA_DECODE_TWIN="1")
            )
            from vllm.models.mistral.mistral_large5.amd import (
                sparse_mqa_decode_gfx1151 as twin,
            )

            stub(twin, "num_compute_units", lambda index: 40)
            stub(twin, "_sparse_mqa_pipelined", Recorder("twin"))
            stub(twin, "_merge_splits", Recorder("merge"))
        for fp8 in (True, False):
            layer = object.__new__(mqa.SparseMQAImpl)
            layer.dcp_world_size = layer.pcp_world_size = 1
            layer.__init__(
                16, 256, 0.1, 1, kv_cache_dtype="fp8_ds_mla" if fp8 else "bfloat16"
            )
            expected = mqa.rdna_sparse_mqa_fp8_fwd if fp8 else mqa.triton_sparse_mqa_fwd
            assert layer.kernel is expected
            assert (layer.decode_kernel is expected) == (not enabled)
            kv = torch.empty(
                8,
                1,
                mqa.FP8_ROW_BYTES if fp8 else 512,
                dtype=torch.uint8 if fp8 else torch.bfloat16,
            )
            for m, topk in [(n, 2048) for n in (1, 2, 3, 4, 5, 8)] + [(1, 128)]:
                q = torch.empty(m, 16, 256, dtype=torch.bfloat16)
                idx = torch.zeros(m, 1, topk, dtype=torch.int32)
                out = torch.empty_like(q)
                before = len(trace)
                result = layer.decode_kernel(
                    q,
                    kv,
                    idx,
                    0.1,
                    topk_length=torch.full((m,), 8, dtype=torch.int32),
                    out=out,
                )
                assert result[0] is out
                name, grid, opts = trace[before]
                assert name == (
                    "twin" if enabled and m <= 4 and topk > 128 else "release"
                )
                assert opts["FP8"] == fp8 and opts["BLOCK_N"] == 16
                assert grid == (m, 1, opts["SPLITS"])
                if topk > 128:
                    assert trace[before + 1][:2] == ["merge", (m, 16)]
                else:
                    assert len(trace) == before + 1
    return trace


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
        if path.stem != "mixed":
            assert not {"mx4_wide", "mx4_wide_cache_layers"} & set(
                extra.get("ml5_dense", {})
            )
        if path.stem != "late16":
            assert not {"wide_gdp", "wide_gdp_cache_layers"} & set(
                extra.get("ml5_dense", {})
            )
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

                if not mixed:
                    check_wide_gdp(opts, packed)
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
                    check_strix_grammar(net.lm_head)
                assert events == ["pack", net.lm_head]
                if mixed:
                    check_wide_mx4(opts, packed, net)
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


def check_strix_grammar(layer):
    """Exercise the runner's RC3 path with the head selected by the packed YAML."""
    from unittest.mock import Mock

    import numpy as np
    import torch

    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.models.mistral.mistral_large5.amd.model import MistralLarge5ForCausalLM
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    model = object.__new__(MistralLarge5ForCausalLM)
    torch.nn.Module.__init__(model)
    proc = object.__new__(LogitsProcessor)
    torch.nn.Module.__init__(proc)
    proc.head_dtype = torch.float32
    proc.logits_as_input = False
    proc.vocab_size = proc.org_vocab_size = 262144
    proc.scale = 1.0
    proc.soft_cap = None
    model.logits_processor = proc
    model.lm_head = layer
    cert = Mock(ready=True)
    cert.matches.return_value = True
    layer._certified_mx8 = cert
    sampler = object.__new__(Sampler)
    sampler.sampling_states = NS(temperature=NS(np=np.zeros(1)))
    sampler.needs_logits_processing = np.zeros(1, dtype=bool)
    sampler.get_logprobs_dims = lambda idx: None
    sampler.trace_replay_state = None
    sampler.return_sampling_mask = False
    masks = np.arange(4 * 8192, dtype=np.int32).reshape(4, -1)
    grammar = NS(structured_output_request_ids=["a"], grammar_bitmask=masks)
    batch = NS(
        req_ids=["a"],
        idx_mapping_np=np.array([0]),
        num_reqs=1,
        num_draft_tokens=0,
        has_structured_output_reqs=True,
    )
    fallback = Mock()
    apply_mask = Mock()
    runner = NS(
        model=model,
        sampler=sampler,
        rejection_sampler=None,
        speculative_config=None,
        vocab_size=262144,
        masked_token_ids=None,
        batch_sharder=None,
        lora_config=None,
        model_state=NS(
            select_sample_hidden_states=lambda x, b: x, compute_sample_logits=fallback
        ),
        prompt_logprobs_worker=NS(
            uses_prompt_logprobs=np.zeros(1, dtype=bool), token_id_scores={}
        ),
        structured_outputs_worker=NS(mask_stride=4, apply_grammar_bitmask=apply_mask),
    )
    with (
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        patch("vllm.utils.torch_utils.async_tensor_h2d", side_effect=torch.as_tensor),
        patch.object(
            Sampler, "__call__", return_value=NS(num_sampled=1, num_rejected=0)
        ),
    ):
        for m in range(1, 5):
            x = torch.zeros(m, 3072, dtype=torch.bfloat16)
            cert.return_value = torch.zeros(m, 1)
            batch.logits_indices = torch.arange(m)
            GPUModelRunner.sample(runner, x, batch, grammar)
            assert torch.equal(
                cert.call_args.kwargs["grammar"], torch.from_numpy(masks[:m])
            )
            assert apply_mask.call_args.args[0] is cert.return_value
        assert cert.call_count == 4 and not fallback.called
        batch.req_ids = ["other"]
        fallback.return_value = torch.ones_like(cert.return_value)
        GPUModelRunner.sample(runner, x, batch, grammar)
        assert (
            cert.call_count == 4
            and apply_mask.call_args.args[0] is fallback.return_value
        )
        fallback.assert_called_once_with(x)
    print("RC3 packed head grammar dispatch M1-4 and mismatched request bypass passed")


def check_wide_mx4(opts, packed, net):
    import torch

    from vllm.model_executor.kernels.linear import mxfp8
    from vllm.model_executor.kernels.linear.mxfp4 import rdna_mx4_wide as wide
    from vllm.model_executor.kernels.linear.mxfp8 import rdna
    from vllm.model_executor.layers import utils
    from vllm.models.mistral.mistral_large5.amd import dense_mixed as mx

    switch = "VLLM_ROCM_ML5_MX4_WIDE"
    count = switch + "_CACHE_LAYERS"
    base = {"gpu": "gfx1151"}
    assert mx.mx4_wide_cache_layers(base) is None
    assert packed.cache_layers == 16
    with patch.dict(os.environ, {switch: "0"}):
        assert mx.mixed_config(packed.args, opts, 1, True).cache_layers is None
    with patch.dict(os.environ, {switch: "1", count: "0"}):
        assert mx.mx4_wide_cache_layers(opts) == 0
        assert mx.mx4_wide_cache_layers(dict(opts, gpu="gfx1201")) is None
    with patch.dict(os.environ, {switch: "1", count: "16"}):
        assert mx.mx4_wide_cache_layers(base) == packed.cache_layers
    for layers in (32, 33, -1):
        with patch.dict(os.environ, {count: str(layers)}):
            try:
                cfg = mx.mixed_config(packed.args, opts, 1, True)
            except ValueError:
                assert layers != 32
            else:
                assert layers == cfg.cache_layers == 32

    # Simulate the packed checkpoint on meta tensors. Only device work is mocked.
    gdp, dense = [], []
    decay = torch.nn.Linear(3072, 96, bias=False, device="meta", dtype=torch.bfloat16)
    for name in packed.expected:
        path = name.removeprefix("language_model.")
        layer = net.get_submodule(path)
        n, k = packed.shard(name)
        method = layer.quant_method
        method.processed = True
        if name == mx.HEAD:
            method.draft_source = layer.weight
            shape, dtype = (n, k), torch.float8_e4m3fn
        else:
            assert method.wide
            shape, dtype = (n, k // 2), torch.uint8
            if isinstance(method, mx.PackedMx4Gdp):
                gdp.append(layer)
                net.get_submodule(path.rsplit(".", 1)[0]).w_decay_beta = decay
            else:
                dense.append(layer)
        layer.weight = torch.nn.Parameter(
            torch.empty(shape, dtype=dtype, device="meta"), requires_grad=False
        )
        layer.weight_scale = layer.weight.new_empty((n, k // 32), dtype=torch.uint8)

    with (
        patch.object(torch.nn.Parameter, "is_cuda", True),
        patch.object(
            mxfp8, "rdna_mx8_exact", NS(scales_exact=lambda *_: True), create=True
        ),
        patch.object(wide, "expand_panel") as build,
        patch.object(torch.accelerator, "synchronize"),
    ):
        packed.audit(net)
        assert build.call_count == 16
    assert [hasattr(layer, "_mx4_panel") for layer in gdp] == [True] * 16 + [False] * 16
    assert not any(key.endswith("_mx4_panel") for key in net.state_dict())

    def result(x, w, *_):
        return x.new_empty((x.shape[0], w.shape[0]))

    with (
        patch.multiple(
            torch.ops.vllm,
            ml5_rdna_mx4_gdp_wide=mx._gdp_wide,
            ml5_rdna_mx4_gdp_pair_wide=mx._gdp_pair_wide,
            ml5_rdna_mx4_dense_wide=mx._dense_wide,
        ),
        patch.object(mx, "_gdp", side_effect=mx._gdp_fake) as small,
        patch.object(mx, "_gdp_pair", side_effect=mx._gdp_pair_fake) as pair,
        patch.object(torch.ops.vllm, "rdna_mx4_w4a16", side_effect=result) as ffn,
        patch.object(wide, "expand_panel") as expand,
        patch.object(wide, "panel_gemm", side_effect=result) as gemm,
        patch.object(utils, "rocm_unquantized_gemm_impl", side_effect=result) as beta,
        patch.dict(
            sys.modules,
            {
                mxfp8.__name__ + ".rdna_mx4_dense": NS(
                    expand_mx4=lambda w, s: w, apply_relu2=lambda y, clamp: y
                )
            },
        ),
        patch.object(rdna, "rdna_bf16_prefill", side_effect=result) as prefill,
    ):
        for m in (1, 2, 3, 4, 5, 2047, 2048, 2049, 8192):
            x = torch.empty((m, 3072), dtype=torch.bfloat16, device="meta")
            y = gdp[0].quant_method.apply(gdp[0], x)
            z, b = gdp[-1].quant_method.apply_with_decay(gdp[-1], x, decay)
            assert y.shape == z.shape == (m, 18432) and b.shape == (m, 96)
            for layer in dense[:2]:
                n, half = layer.weight.shape
                clamp = 16.0 if n == 12288 else 0.0
                out = layer.quant_method.apply_weights(
                    layer, x.new_empty((m, 2 * half)), relu2_clamp=clamp
                )
                assert out.shape == (m, n)
            ops = (small, pair, ffn, expand, gemm, beta, prefill)
            counts = (1, 1, 2, 0, 0, 0, 0) if m < 2048 else (0, 0, 0, 1, 2, 1, 2)
            assert tuple(op.call_count for op in ops) == counts, m
            for op in ops:
                op.reset_mock()
    print("Mixed 16 cached + 16 scratch, GDP pair, W1/W2 and M2048 cutoff passed")


def check_wide_gdp(opts, packed):
    import torch

    from vllm.model_executor.kernels.linear.mxfp8 import rdna_mx8_wide as wide
    from vllm.models.mistral.mistral_large5.amd import rdna_gdp as gdp
    from vllm.models.mistral.mistral_large5.amd.dense_mx8 import PackedLinear

    assert packed.cache_layers == 8
    assert gdp.wide_gdp_cache_layers({}) is None
    with patch.dict(os.environ, VLLM_ROCM_ML5_MX8_WIDE_GDP="0"):
        assert gdp.wide_gdp_cache_layers(opts) is None
    with patch.dict(os.environ, VLLM_ROCM_ML5_MX8_WIDE_GDP_CACHE_LAYERS="0"):
        assert gdp.wide_gdp_cache_layers(opts) == 0
    with patch.dict(
        os.environ,
        VLLM_ROCM_ML5_MX8_WIDE_GDP="1",
        VLLM_ROCM_ML5_MX8_WIDE_GDP_CACHE_LAYERS="8",
    ):
        assert gdp.wide_gdp_cache_layers({}) == packed.cache_layers

    weight = torch.empty((18432, 3072), device="meta", dtype=torch.float8_e4m3fn)
    scales = weight.new_empty((18432, 96), dtype=torch.uint8)
    panel = weight.new_empty(weight.shape, dtype=torch.bfloat16)
    x = panel[:8192]
    method = PackedLinear()
    method.gpu, method.project = packed.gpu, packed.project
    method.shape, method.processed = tuple(weight.shape), True
    layer = NS(weight=weight, weight_scale=scales)
    assert method.apply(layer, x).shape == (8192, 18432)
    with (
        patch.object(gdp, "GFX1151", True),
        patch.object(torch.ops.vllm, "ml5_strix_mx8_gdp", gdp._project),
        patch.object(
            wide, "strix_mx8_wide", return_value=x.new_empty((49, 18432))
        ) as fused,
        patch.object(
            wide, "expand_then_dense", return_value=x.new_empty((8192, 18432))
        ) as expand,
        patch.object(
            wide, "panel_gemm", return_value=x.new_empty((8192, 18432))
        ) as cached,
    ):
        method.apply(layer, x)
        layer._ml5_gdp_panel = panel
        method.apply(layer, x[:49])
        method.apply(layer, x)
        for launch in (fused, expand, cached):
            launch.assert_called_once()
    print("late16 wide GDP profile, 8 panels, overrides and prefill dispatch passed")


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
        # Only four standalone batch routing definitions may be inserted.
        decode = "vllm/models/mistral/mistral_large5/amd/rdna_decode.py"
        source = (root / decode).read_bytes()
        start = source.index(b"@triton.jit\ndef _take_best(")
        end = source.index(b"def route(", start)
        added = ast.parse(source[start:end]).body
        assert all(isinstance(node, ast.FunctionDef) for node in added)
        assert [node.name for node in added] == [
            "_take_best",
            "_store_route",
            "_route_batch",
            "route_batch",
        ]
        assert source[:start] + source[end:] == (temp / decode).read_bytes()
        for name in (
            "model_executor/layers/quantization/online/base.py",
            "model_executor/layers/quantization/online/mxfp8.py",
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
        for ext in (".mqa", ".json", ""):
            orig = (temp / ("release" + ext)).read_bytes()
            assert orig == (temp / ("trunk" + ext)).read_bytes(), ext
            print(
                "Identical",
                len(orig),
                "bytes",
                {
                    ".mqa": "sparse MQA trace",
                    ".json": "dispatch trace",
                    "": "CPU outputs",
                }[ext],
            )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        child(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[2]).name != "release")
    else:
        main()
