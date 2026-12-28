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
        pytest.skip("native MXFP4 experts require ROCm gfx950")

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


requires_gfx950 = pytest.mark.skipif(
    not RocmTritonMxfp4Mxfp8Experts._supports_current_device(),
    reason="FlyDSL MXFP4 experts require ROCm gfx950",
)


@requires_gfx950
@pytest.mark.parametrize("intermediate", [2048, 4096])
def test_flydsl_experts_selected_for_measured_shape(intermediate):
    from vllm.models.mistral.mistral5.amd.mxfp4_experts_gfx950 import (
        MistralFlydslMxfp4Experts,
    )

    moe = replace(
        _clamped_moe_config(hidden=768, intermediate=intermediate),
        num_experts=512,
        num_local_experts=512,
        num_logical_experts=512,
        experts_per_token=10,
    )
    method = MistralMxfp4Mxfp8MoEMethod(moe)
    assert method.mxfp4_backend == BACKEND
    flydsl = intermediate == 4096
    expected = MistralFlydslMxfp4Experts if flydsl else RocmTritonMxfp4Mxfp8Experts
    assert method.experts_cls is expected


@pytest.fixture(scope="module")
def nano_tp1_experts():
    torch.manual_seed(0)

    def packed(n, k):
        w = torch.randint(256, (512, n, k // 2), dtype=torch.uint8, device="cuda")
        s = torch.randint(119, 124, (512, n, k // 32), dtype=torch.uint8, device="cuda")
        return w, s

    w1, s1 = packed(4096, 768)
    w2, s2 = packed(768, 4096)
    return w1, s1, w2, s2


def _triton_routes(x, w1, s1, w2, s2, ids, weights):
    """The FP32 GEMM2 rows of the Triton experts, one per route."""
    from vllm.model_executor.layers.fused_moe.experts.rocm_triton_mxfp4_moe import (
        fused_mxfp4_experts,
    )

    routes = ids.numel()
    ws13 = x.new_empty(routes, w1.shape[1])
    ws2 = x.new_empty(routes, 2 * x.shape[1])
    out = torch.empty_like(x)
    fused_mxfp4_experts(out, x, w1, s1, w2, s2, ids, weights, ws13, ws2, 16.0)
    return ws2.view(torch.float32).view(*ids.shape, -1)


def _routes(tokens, skewed):
    if skewed:
        # Every token on the same ten experts, one masked token.
        ids = torch.arange(10, device="cuda", dtype=torch.int32).repeat(tokens, 1)
        ids[-1] = -1
    else:
        ids = torch.rand(tokens, 512, device="cuda").topk(10).indices.int()
        ids[0, -1] = -1
    weights = torch.rand(tokens, 10, device="cuda").softmax(-1)
    return ids, weights.masked_fill(ids < 0, 0.0)


@requires_gfx950
@pytest.mark.parametrize("skewed", [False, True])
@pytest.mark.parametrize("tokens", [1, 4, 64, 65, 160, 161, 1024, 4097])
def test_flydsl_experts_match_triton(monkeypatch, nano_tp1_experts, tokens, skewed):
    """FlyDSL reproduces the Triton routes bit for bit and sums them in torch order.

    Decode runs 16-row MFMA tiles, which the Triton experts use in batch-invariant
    mode. Prefill runs 32-row tiles, as Triton does for more than 64 tokens.
    """
    import vllm.envs as envs
    from vllm.models.mistral.mistral5.amd.mxfp4_decode_gfx950 import (
        fused_mxfp4_experts_decode,
    )
    from vllm.models.mistral.mistral5.amd.mxfp4_experts_gfx950 import (
        MAX_DECODE_TOKENS,
    )
    from vllm.models.mistral.mistral5.amd.mxfp4_prefill_gfx950 import (
        fused_mxfp4_experts_prefill,
        preshuffle_expert_weights,
    )

    decode = tokens <= MAX_DECODE_TOKENS
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", decode)
    run = fused_mxfp4_experts_decode if decode else fused_mxfp4_experts_prefill
    shuffled = preshuffle_expert_weights(*nano_tp1_experts)
    # Gate values on both sides of the activation's identity range.
    scale = torch.logspace(-2, 1, tokens, device="cuda")[:, None]
    x = (torch.randn(tokens, 768, device="cuda") * scale).bfloat16()
    ids, weights = _routes(tokens, skewed)
    out = torch.full_like(x, float("nan"))
    run(out, x, *shuffled, ids, weights)
    down = _triton_routes(x, *nano_tp1_experts, ids, weights)
    assert torch.equal(out, down.sum(dim=1).bfloat16())
    # Replays read the routes of the current batch.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(out, x, *shuffled, ids, weights)
    ids.copy_(ids.flip(0))
    weights.copy_(weights.flip(0))
    out.fill_(float("nan"))
    graph.replay()
    down = _triton_routes(x, *nano_tp1_experts, ids, weights)
    assert torch.equal(out, down.sum(dim=1).bfloat16())


@requires_gfx950
@pytest.mark.parametrize("skewed", [False, True])
@pytest.mark.parametrize("tokens", [161, 1024, 4096])
def test_flydsl_fragment_experts_match_triton(nano_tp1_experts, tokens, skewed):
    """The fragment-order prefill experts give the same bits as the Triton routes."""
    from vllm.models.mistral.mistral5.amd.mxfp4_fragment_gfx950 import (
        fused_mxfp4_experts_fragment,
    )
    from vllm.models.mistral.mistral5.amd.mxfp4_prefill_gfx950 import (
        preshuffle_expert_weights,
    )

    shuffled = preshuffle_expert_weights(*nano_tp1_experts)
    scale = torch.logspace(-2, 1, tokens, device="cuda")[:, None]
    x = (torch.randn(tokens, 768, device="cuda") * scale).bfloat16()
    ids, weights = _routes(tokens, skewed)
    out = torch.full_like(x, float("nan"))
    fused_mxfp4_experts_fragment(out, x, *shuffled, ids, weights)
    down = _triton_routes(x, *nano_tp1_experts, ids, weights)
    assert torch.equal(out, down.sum(dim=1).bfloat16())


@requires_gfx950
def test_flydsl_activation_keeps_fp8_codes():
    """Every BF16 gate value gives the FP8 codes and block scale of the tanh formula."""
    from vllm.models.mistral.mistral5.amd import mxfp4_prefill_gfx950 as flydsl

    def round8(v):
        return (65536 * v.double() - (65535 * v).double()).float()

    def scale_exponent(s):
        return (
            torch.frexp((s / 224).clamp_min(2.0**-126).double())[1]
            - (torch.frexp(s / 224)[0] == 0.5).int()
        )

    def codes(s):
        # The value's own block scale and every larger one that keeps it above zero.
        v = s.double() * torch.exp2(-scale_exponent(s) - torch.arange(20.0)[:, None])
        step = torch.exp2((torch.frexp(v)[1] - 1).clamp_min(-6) - 3.0)
        return torch.round(v / step) * step

    bits = torch.arange(0x4281, dtype=torch.int32)  # 0 to 64, where the clamp is flat
    g = bits.short().view(torch.bfloat16).float()
    g = g[g > 2.0**-50]
    expected = (16 * torch.tanh(g / 16)).bfloat16().float().square().bfloat16().float()

    y = g / 64
    r = torch.full_like(y, flydsl.RELU2_POLY[-1])
    for a in flydsl.RELU2_POLY[-2::-1]:
        r = (r.double() * y.double() + a).float()
    full = (16 * round8((r * y).clamp(0, 1))).square().bfloat16().float()

    quarter = (g / 2).square()
    small = quarter.view(torch.int32) <= flydsl.IDENTITY_MAX
    identity = 4 * quarter.bfloat16().float()
    assert g[small].max() == 1.453125
    for got, where in ((full, slice(None)), (identity, small)):
        assert torch.equal(codes(got[where]), codes(expected[where]))
        assert torch.equal(scale_exponent(got[where]), scale_exponent(expected[where]))


@requires_gfx950
@pytest.mark.parametrize("dead", [0.0, 0.7, 1.0])
def test_flydsl_w2_skip_matches_dense_w2(nano_tp1_experts, dead):
    """Skipping the W2 rows of zero activations leaves every bit of the output."""
    from vllm.models.mistral.mistral5.amd.mxfp4_decode_gfx950 import (
        fused_mxfp4_experts_decode,
    )
    from vllm.models.mistral.mistral5.amd.mxfp4_prefill_gfx950 import (
        preshuffle_expert_weights,
    )
    from vllm.models.mistral.mistral5.amd.mxfp4_w2_skip_gfx950 import w2_to_rows

    w1, s1, w2, s2 = (t.clone() for t in nano_tp1_experts)
    # Positive inputs meet negative weights in the dead columns and positive ones in
    # the others.
    column = torch.rand(512, 4096, 1, device="cuda") < dead
    w1.copy_(torch.where(column, w1 | 0x88, w1 & 0x77))
    rows = w2_to_rows(w2)
    shuffled = preshuffle_expert_weights(w1, s1, w2, s2)
    for tokens in (2, 4, 32, 64, 160):
        x = torch.rand(tokens, 768, dtype=torch.bfloat16, device="cuda")
        ids, weights = _routes(tokens, skewed=False)
        expected = torch.empty_like(x)
        fused_mxfp4_experts_decode(expected, x, *shuffled, ids, weights)
        out = torch.full_like(x, float("nan"))
        fused_mxfp4_experts_decode(out, x, *shuffled, ids, weights, w2_rows=rows)
        assert torch.equal(out, expected)


@requires_gfx950
def test_flydsl_w2_skip_barriers(monkeypatch, tmp_path):
    """No LDS access of the W2 skip kernel may outlive two barriers."""
    import inspect
    import re

    import flydsl.compiler as flyc
    import flydsl.expr as fx

    from vllm.models.mistral.mistral5.amd import mxfp4_w2_skip_gfx950 as skip

    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    monkeypatch.setenv("FLYDSL_DEBUG_DUMP_ASM", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    launch = skip.compile_w2_skip.__wrapped__()
    zero = {fx.Int32: fx.Int32(32), fx.Stream: fx.Stream(None)}
    types = [p.annotation for p in inspect.signature(launch.func).parameters.values()]
    flyc.compile(launch, *[zero.get(t, fx.Int64(0)) for t in types], compile_only=True)
    (path,) = tmp_path.rglob("*_final_isa.s")
    isa = path.read_text()
    # One barrier after the tables, then one per K step on both paths.
    assert isa.count("s_barrier") == 1 + 2 * skip.K_STEPS
    assert re.search(r"vgpr_spill_count: +0\b", isa)
    since, wait = 0, None
    for line in isa.splitlines():
        op, _, args = line.split(";")[0].strip().partition(" ")
        if op.startswith(("ds_read", "ds_write")):
            since, wait = since + 1, None
        elif op == "s_waitcnt" and (count := re.search(r"lgkmcnt\((\d+)\)", args)):
            wait = int(count[1])
        elif op == "s_barrier":
            assert wait is not None and wait <= since, line
            since, wait = 0, None


@requires_gfx950
@pytest.mark.parametrize("tokens", [1, 4, 64, 128])
def test_route_sum_norm_matches_sum_then_rms_norm(default_vllm_config, tokens):
    """The fused route sum and latent norm give the bits of the two steps."""
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.models.mistral.mistral5.amd.mxfp4_prefill_gfx950 import (
        compile_sum_top10,
    )
    from vllm.models.mistral.mistral5.amd.mxfp4_sum_norm_gfx950 import (
        sum_top10_rms_norm,
    )

    torch.manual_seed(0)
    norm = RMSNorm(768, eps=1e-6).cuda().to(torch.bfloat16)
    norm.weight.data.normal_()
    down = torch.randn(tokens * 10, 768, device="cuda")
    ids, _ = _routes(tokens, skewed=False)
    summed = torch.empty(tokens, 768, device="cuda", dtype=torch.bfloat16)
    ptrs = (down.data_ptr(), ids.data_ptr(), summed.data_ptr())
    compile_sum_top10()(*ptrs, tokens, torch.cuda.current_stream())
    out = torch.empty_like(summed)
    sum_top10_rms_norm(down, ids, norm.weight, norm.variance_epsilon, out)
    assert torch.equal(out, norm(summed))


@requires_gfx950
@pytest.mark.parametrize("rows", [40, 64, 72, 128])
def test_route_glue_matches_router_and_down_gemms(rows):
    """One launch gives the bits of the BF16x3 router GEMM and the down GEMM."""
    from vllm.model_executor.layers.fused_moe.router import bf16x3_router_gemm_rocm
    from vllm.model_executor.layers.fused_moe.router.gate_linear import (
        rocm_bf16x3_router_gemm_dispatch_impl,
    )
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
    from vllm.models.mistral.mistral5.amd.route_glue_gfx950 import (
        _project,
        pack_weights,
    )

    torch.manual_seed(0)
    x = torch.randn(rows, 3072, device="cuda").bfloat16()
    gate = (0.05 * torch.randn(512, 3072, device="cuda")).bfloat16().float()
    split = bf16x3_router_gemm_rocm.split_bf16x3(gate)
    assert not split[1:].any()
    down = (0.05 * torch.randn(768, 3072, device="cuda")).bfloat16()
    packed = pack_weights(split[0], down)
    logits, latent = _project(x, packed, gate, split, down)
    assert torch.equal(logits, rocm_bf16x3_router_gemm_dispatch_impl(x, gate, split))
    assert torch.equal(latent, rocm_unquantized_gemm_impl(x, down))


@pytest.mark.parametrize("route_up", [False, True])
def test_route_up_fork_returns_projected_update(monkeypatch, route_up):
    """With `route_up` the fork yields the up-projected update and the forward
    returns it after the join; otherwise the forward norms and projects."""
    from types import SimpleNamespace

    from vllm.models.mistral.mistral5.amd import moe as moe_mod
    from vllm.models.mistral.mistral5.amd.moe import MistralLatentMoE

    latent = torch.randn(4, 8)
    up = torch.nn.Linear(8, 12, bias=False)
    stub = SimpleNamespace(
        route_up=route_up,
        norm_in_route=True,
        overlap=True,
        tp2_shared=False,
        local_route=lambda *args: latent,
        routed_expert_up_proj=lambda x: (up(x), None),
        routed_expert_norm=lambda x: 2 * x,
        shared_experts=lambda x: x,
    )
    stub.branch = lambda x: MistralLatentMoE.branch(stub, x)
    local = stub.branch(torch.randn(4, 12))
    assert local.shape == ((4, 12) if route_up else (4, 8))

    joins = []
    monkeypatch.setattr(moe_mod.overlap_ops, "join", lambda *a: joins.append(a))
    monkeypatch.setattr(moe_mod, "tensor_model_parallel_all_reduce", lambda x: x)
    shared_in = torch.randn(4, 12)
    routed, shared = MistralLatentMoE.forward(stub, shared_in, None, None, local)
    assert len(joins) == 1 and shared is shared_in
    torch.testing.assert_close(routed, up(latent))
