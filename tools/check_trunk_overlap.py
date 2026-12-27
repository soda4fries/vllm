# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU dispatch check for MI TP1 Inductor pins and mixer/PF6 composition."""

import os
import site
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from check_trunk import mi_fixture

ROOT = Path(__file__).resolve().parents[1]


def load_profile(name):
    for line in (ROOT / "profiles" / name).read_text().splitlines():
        if line.startswith("export "):
            key, value = line[7:].split("=", 1)
            os.environ[key] = value
        elif line.startswith("unset "):
            os.environ.pop(line[6:], None)


@contextmanager
def check_pins():
    from torch._inductor.runtime import triton_heuristics as th

    from vllm.models.mistral.mistral_large5.amd import inductor_pins as pins
    from vllm.models.mistral.mistral_large5.amd import model

    class StopInit(Exception):
        pass

    class Config:
        @property
        def model_config(self):
            raise StopInit

    def init():
        try:
            model.MistralLarge5ForCausalLM(vllm_config=Config())
        except StopInit:
            return
        raise AssertionError

    def original(size_hints, configs, **kwargs):
        return configs

    with (
        patch.object(th, "cached_autotune", original),
        patch.object(pins, "_installed", False),
        patch.dict(os.environ, VLLM_ROCM_ML5_PIN_INDUCTOR_CONFIGS="0"),
    ):
        init()
        assert th.cached_autotune is original
        os.environ["VLLM_ROCM_ML5_PIN_INDUCTOR_CONFIGS"] = "1"
        init()
        wrapper = th.cached_autotune
        init()
        assert th.cached_autotune is wrapper and wrapper is not original
        for name, kwargs, warps in pins.PINS:
            match = NS(kwargs=kwargs, num_warps=warps)
            alt = NS(kwargs=kwargs, num_warps=warps * 2)
            other = NS(kwargs={"XBLOCK": 256}, num_warps=warps)
            meta = {"kernel_name": f"triton_red_fused_{name}_0"}
            choices = [alt, match, other]
            assert wrapper({}, choices, inductor_meta=meta) == [match]
            assert wrapper({}, [alt, other], inductor_meta=meta) == [alt, other]
            assert wrapper({}, choices, inductor_meta={"kernel_name": "x"}) is choices
        print(
            "PASS OP0 off, idempotent install, three pins and missing/unknown fallback"
        )
        yield


def check_expert_dispatch(winner):
    import torch

    from vllm.models.mistral.mistral_large5.amd import mxfp4_routed_experts as routed

    modules = {
        routed.__package__ + "." + name: Mock()
        for name in (
            "mxfp4_routed_experts_flydsl",
            "mxfp4_prefill_flydsl_gfx950",
            "gfx950_experts_fragment",
        )
    }
    decode, base, fragment = modules.values()
    with (
        patch.dict(sys.modules, modules),
        patch.object(routed, "GFX950", True),
        patch.object(routed.MistralMxfp4TritonExperts, "__init__", return_value=None),
    ):
        runner = routed.MistralMxfp4FlydslExperts()
        prefill = (
            fragment.fused_mxfp4_experts_fragment
            if winner
            else base.fused_mxfp4_experts_prefill_flydsl
        )
        for rows, fn in ((1, decode.fused_mxfp4_experts_flydsl), (8192, prefill)):
            x = torch.empty((rows, 768), device="meta", dtype=torch.bfloat16)
            w = x.new_empty((512, 4096, 384), dtype=torch.uint8)
            ids = x.new_empty((rows, 10), dtype=torch.int32)
            weights = x.new_empty((rows, 10), dtype=torch.float32)
            out = runner.run_experts(x, w, w, w, w, ids, weights, 16.0)
            assert out is fn.return_value
            fn.assert_called_once()
    print("PASS expert decode and 8K prefill, XOP1", winner)


def check_stack(winner=False):
    import torch

    from vllm.config import CUDAGraphMode
    from vllm.forward_context import override_forward_context
    from vllm.models.mistral.mistral_large5.amd import (
        gdp,
        gfx950_gdp_fused,
        model,
        moe,
        sparse_mqa,
    )
    from vllm.models.mistral.mistral_large5.amd import (
        gfx950_tp1_gdp_expert_overlap as op,
    )

    check_expert_dispatch(winner)

    class GDP(torch.nn.Identity):
        local_k_heads = local_v_heads = 24
        paired_moe = None

    class Sparse(torch.nn.Identity):
        def __init__(self, **kwargs):
            super().__init__()
            self.attn = NS()

    with (
        mi_fixture() as (config, cfg),
        patch.multiple(
            model,
            MistralGDPAttention=GDP,
            MistralSparseMQAAttention=Sparse,
            WideResidualConnection=torch.nn.Identity,
            RMSNorm=torch.nn.Identity,
        ),
        patch.object(torch.cuda, "stream", lambda _: nullcontext()),
        patch.object(torch.cuda, "current_stream", return_value="main"),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        patch.object(torch.Tensor, "record_stream", lambda *_: None),
    ):
        config.wide_residual_max_forget = 1
        cfg.speculative_config = None
        layers = cfg.compilation_config.static_forward_context

        def build(linear, mode):
            os.environ["VLLM_ROCM_ML5_TP1_GDP_EXPERT_OVERLAP"] = mode
            return model.MistralLarge5DecoderLayer(
                vllm_config=cfg,
                config=config,
                spec=NS(
                    has_ffn=True,
                    is_moe=True,
                    is_linear_attention=linear,
                    has_indexer=True,
                    layer_idx=0,
                ),
                topk_indices_buffer=torch.empty(1),
                prefix=f"layer{len(layers)}",
            )

        assert not build(False, "gdp").mlp.tp1_mixer_overlap
        assert build(True, "gdp").mlp.tp1_mixer_overlap
        for key in ("VLLM_ROCM_ML5_TP1_ROUTE_UP", "VLLM_ROCM_ML5_TP1_H24_PIPELINE"):
            with patch.dict(os.environ, {key: "1"}):
                assert not build(True, "all").mlp.tp1_mixer_overlap
        with patch.object(cfg.parallel_config, "tensor_parallel_size", 2):
            assert not build(True, "all").mlp.tp1_mixer_overlap

        ctx = NS(no_compile_layers=layers, cudagraph_runtime_mode=CUDAGraphMode.NONE)
        x = torch.arange(8192 * 2).view(-1, 2).bfloat16()
        events = []

        def route(a, b):
            assert a is b is x
            events.append("route")
            return a + 1

        def prefill(qkv, logits, out):
            slots = torch.zeros(1, dtype=torch.int32)
            metadata = NS(
                prefill_state_indices=slots,
                prefill_query_start_loc=torch.tensor([0, len(x)], dtype=torch.int32),
                prefill_has_initial_state=slots.bool(),
                num_prefills=1,
                num_prefill_tokens=len(x),
            )
            attn = NS(
                kv_cache=(None, None),
                local_v_heads=24,
                num_householder=3,
                _gates=lambda _: (torch.empty(len(x), 24), None),
            )
            gdp.MistralGDPAttention._prefill_fused(
                attn, metadata, qkv, logits, out, slots, None
            )

        with (
            override_forward_context(ctx),
            patch.object(gdp, "async_tensor_h2d", lambda x, device: x),
            patch.object(
                gfx950_gdp_fused,
                "gdp_prefill_fused_gfx950_supported",
                return_value=True,
            ),
            patch.object(gfx950_gdp_fused, "_get_workspace", return_value=None),
            patch.object(
                gfx950_gdp_fused, "_launch_stage_a", lambda *a: events.append("A")
            ),
            patch.object(
                gfx950_gdp_fused, "_launch_stage_b", lambda *a: events.append("B")
            ),
        ):
            serial = build(True, "off").mlp
            assert not serial.tp1_mixer_overlap
            serial.local_route = route
            expected = moe._fork(x, 2, serial.name)
            moe._join_inplace(expected, x, x, serial.name)
            assert events == ["route"] and not op._pending
            for kind in ("pf6", "sparse", "skipped"):
                linear = kind != "sparse"
                layer = build(linear, "all")
                m = layer.mlp
                assert m.tp1_mixer_overlap and m.tp1_prefill_fork is None
                m.start, m.done = Mock(), Mock()
                m.done.wait.side_effect = lambda: events.append("join")
                m.local_route = route
                m.latent_size = 2
                events.clear()
                local = moe._fork(x, 2, m.name)
                assert not events and m.name in op._pending
                if kind == "pf6":
                    gdp._gfx950_flydsl_fused.cache_clear()
                    entry = gdp._gfx950_flydsl_fused()[0]
                    assert entry is (
                        gfx950_gdp_fused.gdp_prefill_fused_gfx950_opt
                        if winner
                        else gfx950_gdp_fused.gdp_prefill_fused_gfx950
                    )
                    layers["gdp"] = layer.self_attn
                    layer.self_attn._forward_core = prefill
                    gdp.mistral_large5_amd_gdp_attention(x, x, x, "gdp")
                    assert events == ["route", "A", "B"]
                elif not linear:
                    sparse_mqa.SparseMQAImpl.forward(
                        None,
                        layer.self_attn.attn,
                        x,
                        x,
                        x,
                        x,
                        None,
                        torch.empty_like(x),
                    )
                    assert events == ["route"]
                moe._join_inplace(local, x, x, m.name)
                assert events[-1] == "join" and events.count("route") == 1
                assert not op._pending and torch.equal(local, expected)
                m.done.record.assert_called_once()
                m.done.wait.assert_called_once()
                print("PASS OP1 all", kind, events)
            for n in (1, 4, 4095, 4096, 8192, 16384, 16385):
                assert op.eligible(m, n) == (4096 <= n <= 16384)
            for mode in (CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL):
                with patch.object(ctx, "cudagraph_runtime_mode", mode):
                    assert not op.eligible(m, 8192)
            with patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ):
                assert not op.eligible(m, 8192)
            with patch.object(
                op.BreakableCUDAGraphCapture, "is_active", return_value=True
            ):
                assert not op.eligible(m, 8192)
            print("PASS TP2, route-up, pipeline, row and capture guards")
            if winner:
                return
            with patch.dict(os.environ):
                load_profile("locked-c64.env")
                load_profile("gfx950-tp1-c64-stack.env")
                check_op2(build, cfg)


@contextmanager
def record_route_norm(m, events):
    """Exercise routed expert dispatch while replacing device launchers on CPU."""
    from importlib import import_module

    import torch

    from vllm.models.mistral.mistral_large5.amd import (
        gfx950_sum_norm as sn,
    )
    from vllm.models.mistral.mistral_large5.amd import mxfp4_routed_experts as routed

    # Import the real decode entry point without an AITER installation.
    stubs = {
        name: Mock()
        for name in (
            "aiter",
            "aiter.ops.flydsl.kernels",
            "aiter.ops.flydsl.kernels.qkv_chain_cooperative",
            "aiter.ops.flydsl.kernels.qkv_front_common",
            "aiter.ops.shuffle",
            "aiter.utility",
        )
    }
    prefill = routed.__package__ + ".mxfp4_prefill_flydsl_gfx950"
    stubs[prefill] = NS(fused_mxfp4_experts_prefill_flydsl=lambda x, *a, **kw: x)
    with patch.dict(sys.modules, stubs):
        decode = import_module(".mxfp4_routed_experts_flydsl", routed.__package__)

        weight = torch.ones(768, dtype=torch.bfloat16)
        eps = 1e-5
        dummy = torch.empty(1)
        w1 = dummy.expand(512, 4096, 1)

        def experts(x, gate):
            ids = torch.zeros(len(x), 10, dtype=torch.int32)
            return routed.fused_mxfp4_experts(
                x, w1, dummy, dummy, dummy, ids, ids.float(), 16.0, shuffled=True
            )

        def fused(down, ids, w, epsilon, out):
            assert down.shape == (len(out) * 10, 768) and ids.shape == (len(out), 10)
            assert w is weight and epsilon == eps
            events.append("sum_norm")
            return out.fill_(1)

        def fallback(x, w, epsilon):
            assert w is weight and epsilon == eps
            events.append("rms_norm")
            return x + 1

        m.routed_expert_norm.weight = weight
        m.routed_expert_norm.variance_epsilon = eps
        m.experts = experts

        def noop(**kw):
            return lambda *args: None

        with (
            patch.multiple(routed, MAX_DECODE_TOKENS=160, GFX950=True),
            patch.multiple(
                decode,
                compile_prep_quant_sort=noop,
                compile_stage1_w1_act_quant=noop,
                compile_stage2_w2=noop,
                compile_sum_top10=lambda **kw: lambda *args: events.append("sum"),
            ),
            patch.object(sn, "run", fused),
            patch.object(torch.ops.vllm_aiter, "rms_norm", fallback, create=True),
            patch.object(
                m.routed_expert_norm,
                "forward",
                lambda x: events.append("post_norm") or x,
            ),
        ):
            yield
            assert sn.take_pending() is None


def check_op2(build, cfg):
    """Run the actual shared MLP and custom op with CPU launch recorders."""
    from importlib import reload

    import torch
    import yaml

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.kernels.linear.mxfp8.aiter import (
        AiterFlyDSLMxfp8LinearKernel,
    )
    from vllm.models.mistral.mistral_large5.amd import (
        gfx950_tp1_gdp_expert_overlap as op1,
    )
    from vllm.models.mistral.mistral_large5.amd import mlp, moe

    def select(op2, a13):
        os.environ["NC48_OP2_MX8_UP"] = op2
        os.environ["NC48_ML5_MX8_UP"] = a13
        reload(mlp)

    assert os.environ["VLLM_ROCM_ML5_PIN_INDUCTOR_CONFIGS"] == "1"
    mode = os.environ["VLLM_ROCM_ML5_TP1_GDP_EXPERT_OVERLAP"]
    backend = os.environ["NC48_OP2_MX8_UP"]
    assert mode == "all" and backend == "flydsl"
    assert os.environ["NC48_ML5_MX8_UP"] == "off"
    select("off", "off")
    assert mlp.GFX950 and mlp._MX8_UP == "off"
    assert not hasattr(torch.ops.vllm, "ml5_op2_mx8_up")
    select("off", "triton")
    assert mlp.fused_up.__module__.endswith(".gfx950_mx8_dispatch")
    select(backend, "triton")
    from vllm.models.mistral.mistral_large5.amd import gfx950_op2_up as op2

    assert mlp.fused_up is op2.op2_up and mlp._MX8_UP == "flydsl"
    with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
        try:
            op2.relu2_table(torch.device("cpu"))
        except RuntimeError as exc:
            assert "before graph capture" in str(exc)
        else:
            raise AssertionError("cold LUT build during capture")
    events = []
    fp8 = torch.float8_e4m3fn
    key = mlp.kMxfp8Dynamic

    def activation(rows, width):
        data = torch.empty(rows, width, dtype=fp8)
        scale = torch.empty(rows, width // 32, dtype=torch.uint8)
        return mlp.QuantizedActivation(data, scale, torch.bfloat16, data.shape, key)

    def down(q):
        assert q.quant_key == key and q.orig_dtype == torch.bfloat16
        assert q.data.dtype == fp8 and q.scale.dtype == torch.uint8
        assert q.data.shape == q.orig_shape == (len(q.data), 4096)
        assert q.scale.shape == (len(q.data), 128)
        events.append("w2")
        return torch.empty(len(q.data), 2), None

    def released(x, w, xs, ws, dtype):
        assert dtype == torch.bfloat16 and xs.dtype == torch.float8_e8m0fnu
        events.append("aiter")
        return torch.empty(len(x), 4096, dtype=dtype)

    def quantize(up, clamp):
        assert clamp == 16 and up.dtype == torch.bfloat16
        events.append("relu2")
        return activation(len(up), 4096)

    def shared():
        layer = mlp.ClampedReLU2FeedForward.__new__(mlp.ClampedReLU2FeedForward)
        torch.nn.Module.__init__(layer)
        layer.clamp_scale = 16.0
        layer.w1 = NS(
            bias=None,
            weight=torch.empty(4096, 3072, dtype=fp8),
            weight_scale=torch.empty(4096, 96, dtype=torch.float8_e8m0fnu),
            quant_method=NS(kernel=object.__new__(AiterFlyDSLMxfp8LinearKernel)),
        )
        layer.w2 = Mock(
            side_effect=down, _input_quant_key=key, requires_unquantized_input=False
        )
        return layer

    profile = yaml.safe_load((ROOT / "profiles/c64-i4.yaml").read_text())
    assert profile["prefill-schedule-interval"] == 4
    cfg.speculative_config = NS(**profile["speculative-config"])
    cfg.num_scheduled_spec_tokens = cfg.speculative_config.num_speculative_tokens
    sn = reload(moe.gfx950_sum_norm)
    assert sn.ENABLED
    with patch.object(cfg.parallel_config, "tensor_parallel_size", 2):
        assert not build(True, mode).mlp.norm_in_route
    with patch.dict(os.environ, VLLM_ROCM_ML5_TP1_ROUTE_UP="1"):
        assert not build(True, mode).mlp.norm_in_route
    m = build(True, mode).mlp
    assert m.norm_in_route and m.latent_size == 768
    assert m.overlap_max_rows == 128 and m.tp1_mixer_overlap
    m.start, m.done = Mock(), Mock()
    m.done.wait.side_effect = lambda: events.append("join")

    class Projection(torch.nn.Module):
        def forward(self, x):
            return x, None

    m.gate = Projection()
    m.routed_expert_down_proj = Projection()
    m.routed_expert_up_proj = Projection()
    for backend in ("flydsl", "triton"):
        select(backend, "off")
        m.shared_experts = layer = shared()
        assert mlp.fused_up is op2.op2_up
        x = activation(32, 3072)
        assert op2.op2_up(layer, x.data, backend) is None
        with patch.object(x, "data", x.data[:, :1536]):
            assert op2.op2_up(layer, x, backend) is None
        with patch.object(layer.w1, "bias", torch.empty(1)):
            assert op2.op2_up(layer, x, backend) is None
        with patch.object(layer.w2, "requires_unquantized_input", True):
            assert op2.op2_up(layer, x, backend) is None
        q, s = torch.ops.vllm.ml5_op2_mx8_up(
            x.data.to("meta"),
            layer.w1.weight.to("meta"),
            x.scale.to("meta"),
            layer.w1.weight_scale.to("meta"),
            backend,
        )
        assert q.shape == (32, 4096) and s.shape == (32, 128)
        with (
            record_route_norm(m, events),
            patch.object(moe, "tensor_model_parallel_all_reduce", lambda t: t),
            patch.object(op2, "relu2_table", return_value=None),
            patch.object(op2, "_run_flydsl", lambda *_: events.append("flydsl")),
            patch.object(op2, "_run_triton", lambda *_: events.append("triton")),
            patch.object(mlp, "_quantized_relu2", quantize),
            patch.object(rocm_aiter_ops, "gemm_a8w8_blockscale_bpreshuffle", released),
        ):
            for rows in (*range(1, 257), 257, 8192):
                events.clear()
                shortcut = torch.zeros(rows, 768, dtype=torch.bfloat16)
                local = m.fork(shortcut)
                assert (m.name in op1._pending) == (rows == 8192)
                op1.start(m.name)
                routed, _ = m(activation(rows, 3072), shortcut, shortcut, local)
                assert torch.equal(routed, shortcut + 1) and not op1._pending
                assert sn.take_pending() is None
                want = ["sum_norm" if rows <= 160 else "rms_norm"]
                want.extend([backend] if rows <= 256 else ["aiter", "relu2"])
                want.append("w2")
                if rows <= 128 or rows == 8192:
                    want.append("join")
                assert events == want, (rows, events)
            events.clear()
            # No fork must retain the post-reduction normalization.
            short = torch.zeros(4, 768, dtype=torch.bfloat16)
            m(activation(4, 3072), short, short)
            assert events == ["sum", "post_norm", backend, "w2"], events
            events.clear()
            x.scale = x.scale.T.contiguous().T
            layer(x)
            assert events == ["aiter", "relu2", "w2"]
        print("PASS OP2", backend, "M1–256, fallback, O128 + OP1, A13 priority, meta")
    print("PASS SUM_NORM via OP7 alias, M1–257, 8K, no fork, route-up and TP2")


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    for key in list(os.environ):
        if key.startswith(("VLLM_", "NC48_")):
            del os.environ[key]
    load_profile("gfx950-tp1-8k.env")
    os.environ.update(
        VLLM_TARGET_DEVICE="cpu",
        HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
        CUDA_VISIBLE_DEVICES="",
        FLYDSL_GPU_ARCH="gfx950",
        COMPILE_ONLY="1",
    )
    sys.path.insert(0, str(ROOT))
    import torch

    import vllm

    assert torch.version.cuda is None and torch.version.hip is None
    assert Path(vllm.__file__).is_relative_to(ROOT)
    vllm.__path__.append(str(Path(site.getsitepackages()[0]) / "vllm"))
    from vllm import envs

    envs.disable_envs_cache()
    with check_pins(), patch.dict(os.environ):
        check_stack()
    load_profile("winner.env")
    assert envs.VLLM_ROCM_ML5_PIN_INDUCTOR_CONFIGS
    assert envs.VLLM_ROCM_ML5_TP1_GDP_EXPERT_OVERLAP == "all"
    assert envs.VLLM_ROCM_ML5_TP1_PREFILL_FORK == "off"
    assert envs.VLLM_ROCM_ML5_GFX950_GDP_FRAGMENT
    assert envs.VLLM_ROCM_ML5_GFX950_EXPERT_FRAGMENTS
    with check_pins():
        check_stack(winner=True)


if __name__ == "__main__":
    main()
