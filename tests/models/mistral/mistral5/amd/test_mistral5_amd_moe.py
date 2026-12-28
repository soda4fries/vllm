# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.kernels.moe.modular_kernel_tools import common as moe_tools
from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.config import VllmConfig
from vllm.config.quantization import QuantSpec, layer_target_spec_scope
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.rocm_triton_mxfp4_moe import (
    RocmTritonMxfp4Mxfp8Experts,
    _validate_pair,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    make_mxfp4_moe_kernel,
    make_mxfp4_moe_quant_config,
    mxfp4_round_up_hidden_size_and_intermediate_size,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.models.mistral.mistral5.amd.mlp import clamped_relu2
from vllm.models.mistral.mistral5.amd.moe import sigmoid_bias_routing
from vllm.models.mistral.mistral5.amd.mxfp4_routed_experts import (
    MistralMxfp4Mxfp8MoEMethod,
    _checked_weight_loader,
)
from vllm.models.mistral.mistral5.quant_config import Mistral5QuantConfig
from vllm.platforms import current_platform

BACKEND = Mxfp4MoeBackend.ROCM_TRITON_MXFP4_MXFP8


def _clamped_moe_config(*, hidden=96, intermediate=96):
    moe = make_dummy_moe_config(
        num_experts=4,
        experts_per_token=2,
        hidden_dim=hidden,
        intermediate_size=intermediate,
        activation=MoEActivation.CLAMPED_RELU2_NO_MUL,
    )
    return replace(moe, activation_clamped_relu2_limit=16.0)


@pytest.fixture
def mock_gfx950(monkeypatch):
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(
        RocmTritonMxfp4Mxfp8Experts,
        "_supports_current_device",
        staticmethod(lambda: True),
    )


@pytest.mark.parametrize("backend", ["auto", "triton"])
def test_shared_config_selects_packed_gfx950_experts(mock_gfx950, backend):
    config = Mistral5QuantConfig.from_config({"mxfp8_linears": True})
    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = replace(_clamped_moe_config(), moe_backend=backend)
    method = config.get_quant_method(layer, "model.layers.0.mlp.experts")
    assert isinstance(method, MistralMxfp4Mxfp8MoEMethod)
    assert (method.mxfp4_backend, method.experts_cls) == (
        BACKEND,
        RocmTritonMxfp4Mxfp8Experts,
    )
    assert mxfp4_round_up_hidden_size_and_intermediate_size(BACKEND, 96, 192) == (
        96,
        192,
    )


def test_mistral5_uses_shared_quant_registry():
    assert get_quantization_config("mistral5") is Mistral5QuantConfig


def test_oracle_auto_checks_gfx950(mock_gfx950, monkeypatch):
    monkeypatch.setattr(
        RocmTritonMxfp4Mxfp8Experts,
        "_supports_current_device",
        staticmethod(lambda: False),
    )
    with pytest.raises(NotImplementedError, match="current device"):
        MistralMxfp4Mxfp8MoEMethod(_clamped_moe_config())


def test_oracle_auto_does_not_fall_back_for_expert_parallelism(mock_gfx950):
    moe = _clamped_moe_config()
    moe.moe_parallel_config = replace(moe.moe_parallel_config, use_ep=True)
    with pytest.raises(NotImplementedError, match="parallel config"):
        MistralMxfp4Mxfp8MoEMethod(moe)


@pytest.mark.parametrize("backend", ["auto", "triton"])
def test_oracle_rejects_bf16_activation_override(mock_gfx950, backend):
    with (
        layer_target_spec_scope(QuantSpec(activation=None)),
        pytest.raises(ValueError, match="requires native activation"),
    ):
        MistralMxfp4Mxfp8MoEMethod(replace(_clamped_moe_config(), moe_backend=backend))


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"moe_backend": "emulation"}, "moe_backend='emulation'"),
        ({"moe_backend": "triton", "has_bias": True}, "expert bias"),
        ({"moe_backend": "triton", "is_lora_enabled": True}, "LoRA"),
        ({"moe_backend": "triton", "in_dtype": torch.float16}, "requires BF16"),
        ({"moe_backend": "triton", "intermediate_size": 80}, "32-element MX blocks"),
        ({"moe_backend": "triton", "activation_clamped_relu2_limit": None}, "limit"),
    ],
)
def test_oracle_rejects_unsupported_packed_config(mock_gfx950, changes, reason):
    with pytest.raises(ValueError, match=reason):
        MistralMxfp4Mxfp8MoEMethod(replace(_clamped_moe_config(), **changes))


def test_mxfp4_kernel_creation_runs_standard_validation(mock_gfx950):
    scale = torch.empty(4, 96, 3, dtype=torch.uint8)
    quant = make_mxfp4_moe_quant_config(BACKEND, scale, scale)
    assert quant is not None
    with pytest.raises(ValueError, match="parallel config"):
        moe = _clamped_moe_config()
        moe.moe_parallel_config = replace(moe.moe_parallel_config, use_ep=True)
        make_mxfp4_moe_kernel(quant, moe, RocmTritonMxfp4Mxfp8Experts, BACKEND)


def test_modular_harness_propagates_clamp_limit(monkeypatch):
    moe = _clamped_moe_config()
    monkeypatch.setattr(moe_tools, "get_tensor_model_parallel_world_size", lambda: 1)
    group = SimpleNamespace(world_size=1)
    monkeypatch.setattr(moe_tools, "get_pcp_group", lambda: group)
    monkeypatch.setattr(moe_tools, "get_dp_group", lambda: group)
    config = moe_tools.Config(
        Ms=4,
        K=96,
        N=96,
        E=4,
        topks=2,
        dtype=torch.bfloat16,
        quant_config=None,
        prepare_finalize_type=moe_tools.mk.FusedMoEPrepareAndFinalizeModular,
        fused_experts_type=RocmTritonMxfp4Mxfp8Experts,
        world_size=1,
        activation=moe.activation,
    )
    moe_config = moe_tools.make_moe_config(config, VllmConfig())
    assert moe_config.activation_clamped_relu2_limit == 16.0


def test_tanh_clamped_squared_relu():
    x = torch.linspace(-48, 48, 257).bfloat16()
    clamped = 16.0 * torch.tanh(x.float() / 16.0)
    expected = clamped.clamp_min(0).square().bfloat16()
    torch.testing.assert_close(clamped_relu2(x, 16.0), expected)
    assert clamped_relu2(x, 16.0)[-1] < 16**2
    assert clamped_relu2(x, 16.0)[0] == 0


@pytest.mark.parametrize("bias_space", ["logit", "score"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_router_bias_selects_but_does_not_weight(bias_space, device):
    if device == "cuda":
        from vllm.platforms import current_platform

        if not current_platform.is_rocm():
            pytest.skip("requires ROCm")
    logits = torch.tensor(
        [[2.0, 0.0, -2.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], device=device
    )
    bias = torch.tensor([0.0, 0.0, 0.6], device=device)
    weights, ids = sigmoid_bias_routing(
        logits,
        logits,
        2,
        True,
        router_biases=bias,
        bias_space=bias_space,
        routed_scale=2.5,
        is_padding=torch.tensor([False, False, True], device=device),
    )
    expected = torch.tensor(
        [[0, 1 if bias_space == "logit" else 2], [2, 0]], device=device
    )
    torch.testing.assert_close(ids[:2].long(), expected)
    scores = logits[:2].sigmoid().gather(-1, expected)
    torch.testing.assert_close(weights[:2], 2.5 * scores / scores.sum(-1, keepdim=True))
    assert ids[-1].tolist() == [-1, -1]
    assert weights[-1].tolist() == [0.0, 0.0]


def test_router_published_shape_matches_cpu_with_cutoff_tie():
    if not current_platform.is_rocm():
        pytest.skip("requires ROCm")
    experts, topk = 512, 10
    logits = torch.stack(
        (torch.ones(experts), torch.linspace(-2, 2, experts), torch.zeros(experts))
    )
    bias = torch.zeros(experts)
    bias[-1] = 0.5
    padding = torch.tensor([False, False, True])

    def route(device):
        x = logits.to(device)
        return sigmoid_bias_routing(
            x,
            x,
            topk,
            True,
            router_biases=bias.to(device),
            bias_space="logit",
            routed_scale=2.5,
            is_padding=padding.to(device),
        )

    expected_weights, expected_ids = route("cpu")
    assert expected_ids[0].tolist() == [experts - 1, *range(topk - 1)]
    weights, ids = route("cuda")
    torch.testing.assert_close(ids.cpu(), expected_ids)
    torch.testing.assert_close(weights.cpu(), expected_weights)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_logit_bias_router_nan_does_not_win_tie(device):
    if device == "cuda" and not current_platform.is_rocm():
        pytest.skip("requires ROCm")
    logits = torch.tensor([[float("nan"), 1.0, 1.0, 1.0]], device=device)
    weights, ids = sigmoid_bias_routing(
        logits,
        logits,
        2,
        True,
        router_biases=torch.zeros(4, device=logits.device),
        bias_space="logit",
        routed_scale=1.0,
    )
    assert ids.tolist() == [[1, 2]]
    torch.testing.assert_close(weights, torch.full_like(weights, 0.5))


def test_mxfp4_rejects_mismatched_scale_blocks():
    w = torch.zeros((2, 96, 48), dtype=torch.uint8)
    s = torch.zeros((2, 96, 3), dtype=torch.uint8)
    _validate_pair(w, s, 2, 96, 96)
    with pytest.raises(ValueError, match="E8M0"):
        _validate_pair(w, s[:, :, :2].contiguous(), 2, 96, 96)


def test_packed_loader_keeps_e8m0_codes_and_rejects_short_scale():
    class Loader:
        def copy(self, param, src, name, shard, expert, *, return_success):
            del name, shard, expert
            torch.testing.assert_close(src, expected)
            return return_success

    base = Loader()
    load = _checked_weight_loader(base.copy, tp_size=4)
    param = torch.empty(1, 96, 3, dtype=torch.uint8)
    expected = (120 + torch.arange(12, dtype=torch.uint8)).repeat(96, 1)
    scale = expected.view(torch.float8_e8m0fnu)
    assert load(param, scale, "w2_weight_scale", "w2", 0, return_success=True)
    with pytest.raises(ValueError, match="expected"):
        load(param, scale[:, :-1], "w2_weight_scale", "w2", 0)
    with pytest.raises(ValueError, match="torch.uint8"):
        load(param, scale.float(), "w2_weight_scale", "w2", 0)


@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("topk", [2, 10])
@pytest.mark.parametrize(("tokens", "invariant"), [(3, False), (73, False), (73, True)])
def test_native_mxfp4_gfx950_matches_tp_sharded_reference(
    workspace_init, monkeypatch, tp, topk, tokens, invariant
):
    if not RocmTritonMxfp4Mxfp8Experts._supports_current_device():
        pytest.skip("MXFP4 experts require ROCm gfx950, gfx1151 or gfx1201")

    import vllm.envs as envs
    from tests.kernels.moe.modular_kernel_tools.common import (
        WeightTensors,
        reference_mxfp4_mxfp8_moe,
    )

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", invariant)
    torch.manual_seed(42)
    device = "cuda"
    e, h, full_i = max(4, topk + 1), 96, 384  # local I=192/96; masked K tails.
    x = torch.randn(tokens, h, device=device, dtype=torch.bfloat16)
    if topk == 10:
        # A large single input exercises saturation without GEMM1 cancellation
        # at BF16 or MXFP8 rounding boundaries.
        x[1].zero_()
        x[1, 0] = 256
    ids = torch.arange(topk * tokens, device=device, dtype=torch.int32)
    ids = ids.view(tokens, topk) % e
    ids[0, -1] = -1
    ids[-1] = -1
    if topk == 2:
        weights = torch.tensor([0.75, 0.25], device=device)
    else:
        weights = torch.arange(topk, 0, -1, device=device, dtype=torch.float32)
        weights /= weights.sum()
    weights = weights.expand(tokens, -1).clone()
    weights.masked_fill_(ids < 0, 0.0)
    # Independent random low/high nibbles and independent scales per expert,
    # row and K block catch layout errors and accidental w1/w2 scale swaps.
    w1 = torch.randint(0, 256, (e, full_i, h // 2), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (e, h, full_i // 2), dtype=torch.uint8, device=device)
    s1 = torch.randint(119, 124, (e, full_i, h // 32), dtype=torch.uint8, device=device)
    s2 = torch.randint(119, 124, (e, h, full_i // 32), dtype=torch.uint8, device=device)

    moe = replace(
        _clamped_moe_config(hidden=h, intermediate=full_i // tp),
        num_experts=e,
        num_local_experts=e,
        num_logical_experts=e,
        experts_per_token=topk,
    )
    method = MistralMxfp4Mxfp8MoEMethod(moe)
    backend, experts = method.mxfp4_backend, method.experts_cls
    assert backend == BACKEND
    tp_actual, tp_expected = [], []
    for rank in range(tp):
        start, stop = rank * (full_i // tp), (rank + 1) * (full_i // tp)
        q1 = w1[:, start:stop, :].contiguous()
        a1 = s1[:, start:stop, :].contiguous()
        q2 = w2[:, :, start // 2 : stop // 2].contiguous()
        a2 = s2[:, :, start // 32 : stop // 32].contiguous()
        quant = make_mxfp4_moe_quant_config(backend, a1, a2)
        assert quant is not None
        kernel = make_mxfp4_moe_kernel(quant, moe, experts, backend)
        actual = kernel.apply(
            x,
            q1,
            q2,
            weights,
            ids,
            activation=moe.activation,
            global_num_experts=e,
            expert_map=None,
            apply_router_weight_on_input=False,
        )
        assert isinstance(actual, torch.Tensor)
        expected = reference_mxfp4_mxfp8_moe(
            x, WeightTensors(q1, q2, a1, a2), ids, weights, 16.0
        )
        if invariant:
            short = kernel.apply(
                x[:3],
                q1,
                q2,
                weights[:3],
                ids[:3],
                activation=moe.activation,
                global_num_experts=e,
                expert_map=None,
                apply_router_weight_on_input=False,
            )
            torch.testing.assert_close(short, actual[:3], rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.005)
        assert actual[-1].count_nonzero() == 0
        tp_actual.append(actual)
        tp_expected.append(expected)
    torch.testing.assert_close(sum(tp_actual), sum(tp_expected), rtol=0.03, atol=0.01)


def _bf16_experts_reference(x, w1, s1, w2, s2, ids, weights, clamp):
    """Dequantized BF16 experts with FP32 accumulation, one expert at a time."""
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        dequantize_mxfp4_e8m0,
    )

    out = torch.zeros(x.shape, device=x.device, dtype=torch.float32)
    for expert in ids.unique().tolist():
        if expert < 0:
            continue
        rows, slots = (ids == expert).nonzero(as_tuple=True)
        up = dequantize_mxfp4_e8m0(w1[expert], s1[expert], torch.bfloat16)
        down = dequantize_mxfp4_e8m0(w2[expert], s2[expert], torch.bfloat16)
        act = clamped_relu2((x[rows].float() @ up.float().T).to(x.dtype), clamp)
        update = (act.float() @ down.float().T) * weights[rows, slots, None]
        out.index_add_(0, rows, update)
    return out.to(x.dtype)


@pytest.mark.parametrize("tokens", [1, 3, 5, 17, 48, 49, 300, 2560])
def test_gfx1151_experts_match_reference(workspace_init, tokens):
    """NemoChonk-Nano's TP1 shape on BF16 activations: the decode kernels up
    to 48 tokens, the prefill GEMMs above."""
    if not current_platform.is_device_capability((11, 5)):
        pytest.skip("requires gfx1151")
    from vllm.models.mistral.mistral5.amd.mxfp4_experts_gfx1151 import (
        Gfx1151Mxfp4Experts,
    )

    torch.manual_seed(0)
    device = "cuda"
    e, h, i, topk, clamp = 512, 768, 4096, 10, 16.0
    moe = replace(
        _clamped_moe_config(hidden=h, intermediate=i),
        num_experts=e,
        num_local_experts=e,
        num_logical_experts=e,
        experts_per_token=topk,
    )
    method = MistralMxfp4Mxfp8MoEMethod(moe)
    backend, experts = method.mxfp4_backend, method.experts_cls
    assert experts is Gfx1151Mxfp4Experts
    w1 = torch.randint(0, 256, (e, i, h // 2), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (e, h, i // 2), dtype=torch.uint8, device=device)
    s1 = torch.randint(119, 124, (e, i, h // 32), dtype=torch.uint8, device=device)
    s2 = torch.randint(119, 124, (e, h, i // 32), dtype=torch.uint8, device=device)
    # Subnormal E8M0 exponents take the FP32-scaled decode.
    s1[:, 0, 0] = 1
    s2[:, 0, 0] = 0
    kernel = make_mxfp4_moe_kernel(
        make_mxfp4_moe_quant_config(backend, s1, s2), moe, experts, backend
    )
    layer = SimpleNamespace(
        w13_weight=w1, w13_weight_scale=s1, w2_weight=w2, w2_weight_scale=s2
    )
    kernel.fused_experts.process_weights_after_loading(layer)

    x = torch.randn(tokens, h, device=device, dtype=torch.bfloat16)
    # Repeated experts exercise grouped routes; -1 marks a padded route.
    ids = torch.randint(0, 64, (tokens, topk), device=device, dtype=torch.int32)
    ids[0, -1] = -1
    weights = torch.rand(tokens, topk, device=device).masked_fill(ids < 0, 0.0)
    actual = kernel.apply(
        x,
        w1,
        w2,
        weights,
        ids,
        activation=moe.activation,
        global_num_experts=e,
        expert_map=None,
        apply_router_weight_on_input=False,
    )
    expected = _bf16_experts_reference(x, w1, s1, w2, s2, ids, weights, clamp)
    torch.testing.assert_close(
        actual, expected, rtol=0.02, atol=0.01 * expected.abs().max().item()
    )


def test_gfx1151_sorted_prefill_matches_grouped_prefill():
    if not current_platform.is_device_capability((11, 5)):
        pytest.skip("requires gfx1151")
    from vllm.models.mistral.mistral5.amd.mxfp4_prefill_gfx1151 import (
        grouped_prefill,
    )
    from vllm.models.mistral.mistral5.amd.mxfp4_prefill_sorted_gfx1151 import (
        sorted_prefill,
    )

    torch.manual_seed(0)
    device = "cuda"
    tokens, e, h, i, topk = 2560, 512, 768, 4096, 10
    w1 = torch.randint(0, 256, (e, i, h // 2), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (e, h, i // 2), dtype=torch.uint8, device=device)
    s1 = torch.randint(119, 124, (e, i, h // 32), dtype=torch.uint8, device=device)
    s2 = torch.randint(119, 124, (e, h, i // 32), dtype=torch.uint8, device=device)
    s1[:, 0, 0] = 1
    s2[:, 0, 0] = 0
    x = torch.randn(tokens, h, device=device, dtype=torch.bfloat16)
    ids = torch.randint(0, e, (tokens, topk), device=device, dtype=torch.int32)
    ids[::7, -1] = -1
    weights = torch.rand(tokens, topk, device=device).masked_fill(ids < 0, 0.0)
    outputs = []
    for prefill in (grouped_prefill, sorted_prefill):
        act = torch.empty(tokens * topk, i, device=device, dtype=torch.bfloat16)
        down = torch.empty(tokens * topk, h, device=device, dtype=torch.float32)
        out = torch.empty_like(x)
        prefill(x, w1, s1, w2, s2, ids, weights, 16.0, act, down, out)
        outputs.append(out)
    assert torch.equal(outputs[0], outputs[1])


@pytest.mark.parametrize("escapes", [False, True])
@pytest.mark.parametrize("tokens", [1, 3, 5, 17, 48])
def test_gfx1151_packed_scales_match_e8m0(workspace_init, tokens, escapes):
    """Decode on packed scales reproduces the E8M0 kernels bit for bit."""
    if not current_platform.is_device_capability((11, 5)):
        pytest.skip("requires gfx1151")
    from vllm.models.mistral.mistral5.amd.mxfp4_experts_gfx1151 import (
        Gfx1151Mxfp4Experts,
    )

    torch.manual_seed(0)
    device = "cuda"
    e, h, i, topk = 512, 768, 4096, 10
    moe = replace(
        _clamped_moe_config(hidden=h, intermediate=i),
        num_experts=e,
        num_local_experts=e,
        num_logical_experts=e,
        experts_per_token=topk,
    )
    method = MistralMxfp4Mxfp8MoEMethod(moe)
    backend, experts = method.mxfp4_backend, method.experts_cls
    assert experts is Gfx1151Mxfp4Experts
    w1 = torch.randint(0, 256, (e, i, h // 2), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (e, h, i // 2), dtype=torch.uint8, device=device)
    # Four consecutive exponents per row pack into 2-bit offsets.
    s1 = torch.randint(120, 124, (e, i, h // 32), dtype=torch.uint8, device=device)
    s2 = torch.randint(120, 124, (e, h, i // 32), dtype=torch.uint8, device=device)
    if escapes:
        # Rows spanning more than four exponents keep their E8M0 bytes.
        s1[:, ::7, 0] = 110
        s2[:, ::5, 0] = 130
    kernel = make_mxfp4_moe_kernel(
        make_mxfp4_moe_quant_config(backend, s1, s2), moe, experts, backend
    )
    fused = kernel.fused_experts
    fused.process_weights_after_loading(
        SimpleNamespace(
            w13_weight=w1, w13_weight_scale=s1, w2_weight=w2, w2_weight_scale=s2
        )
    )
    assert fused.packed_scales is not None and fused.packs_w1 == (not escapes)

    x = torch.randn(tokens, h, device=device, dtype=torch.bfloat16)
    ids = torch.randint(0, 64, (tokens, topk), device=device, dtype=torch.int32)
    ids[0, -1] = -1
    weights = torch.rand(tokens, topk, device=device).masked_fill(ids < 0, 0.0)

    def run():
        return kernel.apply(
            x,
            w1,
            w2,
            weights,
            ids,
            activation=moe.activation,
            global_num_experts=e,
            expert_map=None,
            apply_router_weight_on_input=False,
        )

    packed = run()
    fused.packed_scales = None
    assert torch.equal(packed, run())


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm")
@torch.inference_mode()
def test_gfx1151_router_matches_single_row_fp32_gemm():
    """Each row's logits are the FP32 GEMM's bits for that row alone."""
    from vllm.models.mistral.mistral5.amd import router_gfx1151 as router

    if not current_platform.is_device_capability((11, 5)):
        pytest.skip("requires gfx1151")
    torch.manual_seed(0)
    weight = (0.02 * torch.randn(512, 3072, device="cuda")).bfloat16().float()
    assert router.pack_router(weight + 2**-20) is None
    packed = router.pack_router(weight)
    assert packed is not None
    x = torch.randn(router.MAX_ROWS, 3072, device="cuda").bfloat16()
    for rows in range(1, router.MAX_ROWS + 1):
        logits = router.router_logits(x[:rows], packed)
        for row in range(rows):
            expected = torch.nn.functional.linear(x[row : row + 1].float(), weight)
            assert torch.equal(logits[row : row + 1], expected)


def _gfx1201_experts_case(tokens):
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )
    from vllm.models.mistral.mistral5.amd.mxfp4_experts_gfx1201 import (
        Gfx1201Mxfp4Experts,
    )

    torch.manual_seed(0)
    device = "cuda"
    e, h, i, topk = 512, 768, 2048, 10
    moe = _clamped_moe_config(hidden=h, intermediate=i)
    moe = replace(
        moe,
        num_experts=e,
        num_local_experts=e,
        num_logical_experts=e,
        experts_per_token=topk,
        moe_parallel_config=replace(moe.moe_parallel_config, tp_size=2),
    )
    method = MistralMxfp4Mxfp8MoEMethod(moe)
    backend, experts = method.mxfp4_backend, method.experts_cls
    assert experts is Gfx1201Mxfp4Experts
    w1 = torch.randint(0, 256, (e, i, h // 2), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (e, h, i // 2), dtype=torch.uint8, device=device)
    s1 = torch.randint(119, 124, (e, i, h // 32), dtype=torch.uint8, device=device)
    s2 = torch.randint(119, 124, (e, h, i // 32), dtype=torch.uint8, device=device)
    # One edge scale per matrix exercises the FP32 decode of extreme scales.
    s1[0, 0, 0] = 1
    s2[0, 0, 0] = 254
    layer = SimpleNamespace(num_experts=e, moe_config=moe)
    w1_k, w2_k, s1_k, s2_k, _, _ = experts.prepare_mxfp4_weights(
        layer, w1, w2.clone(), s1, s2.clone(), None, None, kMxfp8Dynamic
    )
    kernel = make_mxfp4_moe_kernel(
        make_mxfp4_moe_quant_config(backend, s1_k, s2_k), moe, experts, backend
    )
    x = torch.randn(tokens, h, device=device, dtype=torch.bfloat16)
    # Repeated experts exercise multi-route tiles; -1 marks a padded route.
    ids = torch.randint(0, 64, (tokens, topk), device=device, dtype=torch.int32)
    ids[0, -1] = -1
    ids[0, 0] = 0
    weights = torch.rand(tokens, topk, device=device).masked_fill(ids < 0, 0.0)

    def run(rows):
        return kernel.apply(
            x[:rows],
            w1_k,
            w2_k,
            weights[:rows],
            ids[:rows],
            activation=moe.activation,
            global_num_experts=e,
            expert_map=None,
            apply_router_weight_on_input=False,
        )

    return run, (x, w1, w2, s1, s2, ids, weights)


@pytest.mark.parametrize("tokens", [1, 3, 17, 48, 49, 200])
def test_gfx1201_experts_match_reference(workspace_init, tokens):
    """NemoChonk-Nano's TP2 shape on BF16 activations against a dequantized
    torch reference."""
    if not current_platform.is_device_capability((12, 0)):
        pytest.skip("requires gfx1201")
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        dequantize_mxfp4_e8m0,
    )

    run, (x, w1, w2, s1, s2, ids, weights) = _gfx1201_experts_case(tokens)
    actual = run(tokens)
    expected = torch.zeros(tokens, x.shape[1], device=x.device, dtype=torch.float32)
    for expert in ids.unique().tolist():
        if expert < 0:
            continue
        rows, slots = (ids == expert).nonzero(as_tuple=True)
        up = dequantize_mxfp4_e8m0(w1[expert], s1[expert], torch.bfloat16)
        down = dequantize_mxfp4_e8m0(w2[expert], s2[expert], torch.bfloat16)
        act = clamped_relu2((x[rows].float() @ up.float().T).to(x.dtype), 16.0)
        out = (act.float() @ down.float().T) * weights[rows, slots, None]
        expected.index_add_(0, rows, out)
    expected = expected.to(x.dtype)
    torch.testing.assert_close(
        actual, expected, rtol=0.02, atol=0.01 * expected.abs().max().item()
    )


def test_gfx1201_experts_rows_do_not_depend_on_batch(workspace_init):
    """A token gives the same bits in every decode batch and in every prefill
    batch that contains it."""
    if not current_platform.is_device_capability((12, 0)):
        pytest.skip("requires gfx1201")
    run, _ = _gfx1201_experts_case(200)
    decode = run(48)
    for rows in (1, 2, 16, 17):
        assert torch.equal(run(rows), decode[:rows])
    prefill = run(200)
    for rows in (49, 64, 130):
        assert torch.equal(run(rows), prefill[:rows])


@pytest.mark.parametrize("rows", [511, 601, 1024])
def test_tp2_route_matches_replicated_route(monkeypatch, rows):
    """Splitting the gate and routing over two ranks gives every rank the
    routing of the whole batch."""
    from functools import partial

    from vllm.models.mistral.mistral5.amd import moe as moe_mod

    torch.manual_seed(0)
    weight = torch.randn(512, 64)
    biases = torch.randn(512) * 0.1
    x = torch.randn(rows, 64).to(torch.bfloat16)
    hidden = torch.randn(rows, 768)
    route = partial(
        sigmoid_bias_routing, router_biases=biases, routed_scale=2.5, bias_space="logit"
    )

    def gate(inp):
        # A row-wise reduction, so a row's logits do not depend on the batch.
        return (inp.float()[:, None, :] * weight).sum(-1), None

    expected = route(hidden, gate(x)[0], 10, True)
    state: dict = {"rank": 1}

    def all_gather(t, dim):
        state[state["rank"]] = t
        return torch.cat((state.get(0, t), state.get(1, t)), dim=dim)

    monkeypatch.setattr(
        moe_mod, "get_tensor_model_parallel_rank", lambda: state["rank"]
    )
    monkeypatch.setattr(moe_mod.tp2_comm, "all_gather", all_gather)
    moe_mod._tp2_route(hidden, x, 10, True, gate=gate, route=route)
    state["rank"] = 0
    weights, ids = moe_mod._tp2_route(hidden, x, 10, True, gate=gate, route=route)
    assert torch.equal(ids, expected[1])
    assert torch.equal(weights, expected[0])


def test_tp2_comm_falls_back_to_the_tp_communicator(monkeypatch):
    """Without the gfx1201 TP2 kernels, the pair reduce and the gather use
    the TP group's collectives."""
    from types import SimpleNamespace

    from vllm.models.mistral.mistral5.amd import tp2_comm_gfx1201 as tp2_comm

    tp2_comm.install.cache_clear()
    monkeypatch.setattr(
        tp2_comm,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=1, device_communicator=None),
    )
    monkeypatch.setattr(tp2_comm, "tensor_model_parallel_all_reduce", lambda t: 2 * t)
    monkeypatch.setattr(
        tp2_comm, "tensor_model_parallel_all_gather", lambda t, dim: t.repeat(2, 1)
    )
    try:
        x, rest = torch.randn(2, 3), torch.randn(4)
        assert torch.equal(
            tp2_comm._reduce_pair(x, rest), 2 * torch.cat((x.flatten(), rest))
        )
        assert torch.equal(tp2_comm.all_gather(x, 0), x.repeat(2, 1))
    finally:
        tp2_comm.install.cache_clear()


def test_tp2_logits_processor_gathers_through_tp2_comm(monkeypatch):
    """The gfx1201 TP2 logits processor gathers the vocabulary shards along
    the last dimension through the model's gather."""
    from vllm.models.mistral.mistral5.amd import tp2_comm_gfx1201 as tp2_comm

    calls = []

    def all_gather(t, dim):
        calls.append(dim)
        return torch.cat((t, t), dim=dim)

    monkeypatch.setattr(tp2_comm, "all_gather", all_gather)
    head = tp2_comm.TP2LogitsProcessor.__new__(tp2_comm.TP2LogitsProcessor)
    head.use_all_gather = True
    logits = torch.randn(3, 8)
    assert torch.equal(head._gather_logits(logits), torch.cat((logits, logits), 1))
    assert calls == [-1]


def test_gfx1201_route_warmup_covers_offset_shards():
    """The router warm-up runs aligned and one-element-offset scores, with no
    padding mask and with aligned and offset masks."""
    from vllm.models.mistral.mistral5.amd.warmup_gfx1201 import warm_route

    seen = []

    def route(hidden, scores, topk, renorm, *, is_padding):
        assert scores.shape == (1, 512) and topk == 10 and renorm
        mask = None if is_padding is None else is_padding.data_ptr() % 2
        seen.append((scores.data_ptr() % 8, mask))

    warm_route(route, 512, 10, torch.device("cpu"))
    assert len(seen) == 6
    assert {s for s, _ in seen} == {0, 4}
    assert sum(m is None for _, m in seen) == 2
