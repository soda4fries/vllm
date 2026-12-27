# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of the three gfx950 TP1 c64 dispatch paths in fresh processes."""

import os
import site
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
SWITCHES = {
    "VLLM_ROCM_ML5_TOKEN_MQA": "flydsl",
    "VLLM_ROCM_ML5_DENSE_PREFETCH": "1",
    "VLLM_ROCM_ML5_ROUTE_GLUE": "flydsl",
}


def attention(on):
    import torch

    from vllm.models.mistral.mistral_large5.amd import gfx950_token_mqa as k
    from vllm.models.mistral.mistral_large5.amd import sparse_mqa as s

    with patch.object(k, "_zero_row") as zero:
        assert not k.enabled(8)
        assert k.enabled(16) is on
        assert zero.call_count == int(on)
    for m, decode in [(64, 64), (65, 65), (128, 128), (129, 129), (128, 64)]:
        q = torch.empty(m, 16, 128, dtype=torch.bfloat16)
        cache = torch.empty(1, 1, 16, 256)
        out = torch.zeros_like(q)
        layer = NS(topk_indices_buffer=torch.empty(m, 2048, dtype=torch.int32))
        meta = NS(
            num_actual_tokens=m,
            num_decode_tokens=decode,
            token_to_req=torch.zeros(m, dtype=torch.int32),
            block_table=torch.zeros(m, 1, dtype=torch.int32),
        )
        impl = NS(
            token_mqa=on,
            mqa_ahead=False,
            octave_fmt=None,
            scale=1.0,
            dcp_world_size=1,
            decode_kernel=Mock(),
            kernel=Mock(),
        )
        with (
            patch.object(k, "num_compute_units", return_value=256),
            patch.object(k, "run", return_value=out) as fused,
            patch.object(s, "flat_kv_row_view", return_value=(cache, 16)),
            patch.object(
                s,
                "triton_convert_req_index_to_global_index",
                return_value=(layer.topk_indices_buffer, None),
            ) as remap,
        ):
            result = s.SparseMQAImpl.forward(impl, layer, q, q, q, cache, meta, out)
            assert result.data_ptr() == out.data_ptr()
            use = on and m == decode and 65 <= m <= 128
            assert fused.call_count == int(use)
            assert remap.call_count == int(not use)
            assert impl.decode_kernel.call_count == int(not use and m == decode)
            assert impl.kernel.call_count == int(m != decode)


def dense(on):
    import torch

    from vllm.models.mistral.mistral_large5.amd import gfx950_dense_prefetch as k
    from vllm.models.mistral.mistral_large5.amd import gfx950_mx8_act as act

    assert k.ENABLED is on and act.ENABLED
    w = torch.empty(4096, 3072, dtype=torch.float8_e4m3fn)
    ws = torch.empty(4096, 96, dtype=torch.uint8)
    with (
        patch.dict(sys.modules, {"vllm.platforms.rocm": NS(on_gfx950=lambda: True)}),
        patch.object(k, "num_compute_units", return_value=256),
        patch.object(k, "_ascending"),
        patch.object(k, "_launch") as launch,
        patch.object(k, "try_mxfp8_relu2", wraps=k.try_mxfp8_relu2) as attempt,
        patch.object(act, "run") as incumbent,
        patch.object(act, "_report"),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
    ):
        for m in (32, 33, 40, 64, 72, 120, 127, 128):
            x = w.new_empty((m, 3072))
            xs = ws.new_empty((m, 96))
            result = act._project(x, w, xs, ws)
            use = on and m > 32 and m % 8 == 0
            assert attempt.call_count == int(on)
            assert launch.call_count == int(use)
            if use:
                assert incumbent.call_count == 0
                assert result[0].shape == (m, 4096) and result[1].shape == (m, 128)
            else:
                incumbent.assert_called_once_with(x, w, xs, ws)
                assert result is incumbent.return_value
            for spy in (attempt, launch, incumbent):
                spy.reset_mock()


def route(on):
    import torch

    from vllm.models.mistral.mistral_large5 import amd
    from vllm.models.mistral.mistral_large5.amd import gfx950_route_glue as k
    from vllm.models.mistral.mistral_large5.amd.moe import MistralLatentMoE

    split = torch.zeros(3, 512, 3072, dtype=torch.bfloat16)
    gate = Mock(
        allow_rocm_bf16x3_router_gemm=True,
        _bf16x3_weight=split,
        weight=split[0],
        return_value=("gate", None),
    )
    down = Mock(
        weight=split.new_empty((768, 3072)),
        bias=None,
        quant_method=k.UnquantizedLinearMethod(),
        return_value=("down", None),
    )
    layer = NS(
        tp2_router=False,
        gate=gate,
        routed_expert_down_proj=down,
        route_weight=None,
        route_small=False,
        norm_in_route=False,
        experts=Mock(),
    )
    fly = Mock()
    fly.pack_weights.return_value = torch.empty(1)
    fly.route_gemm.return_value = ("gate", "down")
    with (
        patch.object(k, "GFX950", True),
        patch.object(amd, "gfx950_route_glue_fly", fly, create=True),
        patch.dict(sys.modules, {amd.__name__ + ".gfx950_route_glue_fly": fly}),
        patch.object(torch.ops.vllm, "ml5_route_gemm", side_effect=k._project),
        patch.object(k, "rocm_bf16x3_router_gemm_dispatch_impl", return_value="gate"),
        patch.object(k, "rocm_unquantized_gemm_impl", return_value="down"),
    ):
        for term in (1, 2):
            split[term, 0, 0] = 1
            assert not k._eligible(layer)
            split[term, 0, 0] = 0
        layer.tp2_router = True
        assert not k._eligible(layer)
        layer.tp2_router = False
        MistralLatentMoE.process_weights_after_loading(layer)
        assert (layer.route_weight is not None) is on
        assert fly.pack_weights.call_count == int(on)
        for m in (32, 40, 64, 72, 127, 128, 136):
            x = split.new_empty((m, 3072))
            MistralLatentMoE.local_route(layer, x, x)
            layer.experts.assert_called_once_with("down", "gate")
            assert fly.route_gemm.call_count == int(on and m in range(40, 129, 8))
            assert gate.call_count == down.call_count == int(not on)
            for spy in (gate, down, layer.experts, fly.route_gemm):
                spy.reset_mock()
        MistralLatentMoE.local_route(layer, x, x.clone())
        assert gate.call_count == down.call_count == 1


def check(on):
    sys.path.insert(0, str(ROOT))
    import torch

    import vllm

    assert torch.version.hip is torch.version.cuda is None
    assert Path(vllm.__file__).is_relative_to(ROOT)
    vllm.__path__.append(str(Path(site.getsitepackages()[0]) / "vllm"))
    from vllm import envs

    for key in SWITCHES:
        assert (getattr(envs, key) not in ("off", False)) is on
    attention(on)
    dense(on)
    route(on)
    print("PASS CPU c64 K1/K2/K3", "stacked" if on else "off, zero K2 helper calls")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if len(sys.argv) > 1:
        check(sys.argv[1] == "on")
    else:
        cfg = yaml.safe_load((ROOT / "profiles/rc/mi-released-rc2.yaml").read_bytes())
        env = os.environ.copy()
        for key, value in (cfg["env"] | cfg["rows"]["tp1-c64"]["env"]).items():
            if not key.startswith("VLLM_ROCM_ML5_"):
                continue
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value
        for mode, opts in (("off", {}), ("on", SWITCHES)):
            subprocess.run(
                [sys.executable, "-B", __file__, mode], env=env | opts, check=True
            )
