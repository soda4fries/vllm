# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend isolation and wide residual behavior for Mistral 5."""

import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm.models.mistral.mistral5.amd import mtp_serving_mode, verify_device
from vllm.models.mistral.mistral5.amd.model import map_mistral5_weight_name
from vllm.models.mistral.mistral5.amd.mtp import (
    Mistral5MTP,
    _shard_eagle_inputs,
    map_mistral5_mtp_weight_name,
)
from vllm.models.mistral.mistral5.amd.sparse_mqa import (
    MistralSparseMQABackend,
    SparseMQAImpl,
)
from vllm.models.mistral.mistral5.amd.wide_residual import WideResidualConnection
from vllm.platforms import current_platform


@pytest.fixture
def rocm_mistral5_config(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "vllm.platforms.rocm", SimpleNamespace(on_gfx950=lambda: True)
    )
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, decode_context_parallel_size=1
        ),
        kv_transfer_config=None,
        cache_config=SimpleNamespace(kv_offloading_size=None),
        attention_config=SimpleNamespace(hisparse_config=None),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                num_hidden_layers=3,
                hybrid_layer_pattern="M**",
                index_topk=128,
                index_topk_pattern=["D", "F", "S"],
            )
        ),
    )


def test_amd_config_accepts_gdp_full_and_shared_sparse_attention(rocm_mistral5_config):
    verify_device(rocm_mistral5_config)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("pipeline_parallel_size", "pipeline parallelism"),
        ("decode_context_parallel_size", "decode context parallelism"),
    ],
)
@pytest.mark.parametrize(
    "architecture_suffix",
    ["CausalLM", "ConditionalGeneration"],
)
def test_amd_config_rejects_unvalidated_parallelism(
    rocm_mistral5_config, monkeypatch, field, message, architecture_suffix
):
    from vllm.model_executor.models import config as models_config

    monkeypatch.setattr(
        models_config, "current_platform", SimpleNamespace(is_rocm=lambda: True)
    )
    monkeypatch.setattr(
        models_config.HybridAttentionMambaModelConfig,
        "verify_and_update_config",
        lambda _: None,
    )
    setattr(rocm_mistral5_config.parallel_config, field, 2)
    architecture = f"Mistral5For{architecture_suffix}"
    with pytest.raises(NotImplementedError, match=message):
        models_config.MODELS_CONFIG_MAP[architecture].verify_and_update_config(
            rocm_mistral5_config
        )


@pytest.mark.parametrize("connector", ["explicit", "offloading", "hisparse"])
def test_amd_config_rejects_kv_connectors(rocm_mistral5_config, connector):
    if connector == "offloading":
        rocm_mistral5_config.cache_config.kv_offloading_size = 1.0
    elif connector == "hisparse":
        rocm_mistral5_config.attention_config.hisparse_config = SimpleNamespace(
            auto_total_host_mem_gib=1.0
        )
    else:
        rocm_mistral5_config.kv_transfer_config = SimpleNamespace(
            is_kv_transfer_instance=True
        )
    with pytest.raises(NotImplementedError, match="KV connectors"):
        verify_device(rocm_mistral5_config)


@pytest.mark.parametrize(
    "overrides",
    [
        {"index_topk": None},
        {"index_topk_pattern": ["D", "D", "F"]},
        {"index_topk_pattern": None, "index_sharing": ["full", "off", "full"]},
    ],
)
def test_amd_config_rejects_dense_or_off_attention(rocm_mistral5_config, overrides):
    text_config = rocm_mistral5_config.model_config.hf_text_config
    for field, value in overrides.items():
        setattr(text_config, field, value)
    with pytest.raises(NotImplementedError, match="dense/off attention in layer 1"):
        verify_device(rocm_mistral5_config)


def test_amd_sparse_backend_does_not_advertise_dcp_or_kv_connectors():
    assert not SparseMQAImpl.supports_dcp
    assert not MistralSparseMQABackend.supports_kv_connector()


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm")
def test_rocm_entry_points_do_not_import_nvidia():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.models.mistral import mistral5 as ml5
from vllm.models.mistral.mistral5.quant_config import Mistral5QuantConfig
from vllm.platforms import current_platform

for name in ml5.__all__:
    assert ".amd." in getattr(ml5, name).__module__, name
method = "mistral5"
current_platform.verify_quantization(method)
assert get_quantization_config(method) is Mistral5QuantConfig
assert not any("mistral5.nvidia" in name for name in sys.modules)
""",
        ],
        check=True,
        timeout=120,
    )


def test_amd_checkpoint_weight_mapping():
    trunk_weight = "layers.5.attention.indexer.wq_b.qscale_weight"
    draft_weight = "mtp_layers.0.shortcut_moe_pre_norm.weight"
    assert (
        map_mistral5_weight_name(trunk_weight, [0, 0, 1, 1, 2, 3])
        == "model.layers.3.self_attn.indexer.wq_b.qscale_weight"
    )
    assert map_mistral5_weight_name(draft_weight, [0]) is None
    assert (
        map_mistral5_mtp_weight_name(trunk_weight, 52, latent_moe_shortcut=True) is None
    )
    assert (
        map_mistral5_mtp_weight_name(draft_weight, 52, latent_moe_shortcut=True)
        == "model.layers.52.mlp.shortcut_norm.weight"
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_wide_residual_writes_each_stream(dtype):
    connection = WideResidualConnection(num_residuals=3, max_forget=0.1)
    with torch.no_grad():
        connection.read_logit.copy_(torch.tensor([-1.0, 0.0, 1.0]))
        connection.write_logit.copy_(torch.tensor([0.5, 1.0, -0.5]))
        connection.retention_logit.copy_(torch.tensor([2.0, -1.0, 0.0]))
    streams = torch.arange(24, dtype=dtype).reshape(2, 3, 4)
    update = torch.tensor([[2, -3, 4, -5], [6, 7, -8, 9]], dtype=dtype)

    retention = (1 - 0.1 * torch.sigmoid(-connection.retention_logit)).to(dtype)
    write = (2 * torch.sigmoid(connection.write_logit)).to(dtype)
    written = connection.write(streams.flatten(-2), update)
    expected = torch.addcmul(
        streams * retention[None, :, None], update[:, None, :], write[None, :, None]
    )
    torch.testing.assert_close(written, expected.flatten(-2))
    expected_read = torch.einsum(
        "r,brd->bd", torch.sigmoid(connection.read_logit).to(dtype), expected
    )
    torch.testing.assert_close(connection.read(written), expected_read)


@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("precomputed", [False, True])
def test_mtp_embeddings_are_resolved_before_rank_local_projection(tp_size, precomputed):
    input_ids = torch.tensor([2, 3])
    embeds = torch.arange(16).reshape(2, 8)
    hidden = torch.arange(16, 32).reshape(2, 8)
    events = []

    class RankLocalModel(torch.nn.Module):
        def embed_input_ids(self, ids):
            events.append("embedding collective")
            torch.testing.assert_close(ids, input_ids)
            return embeds

        def forward(self, hidden_states, inputs_embeds):
            events.append("compiled projection")
            # The last rank never reads the embedding, but must still join
            # the vocabulary all-reduce when the caller provides token IDs.
            return _shard_eagle_inputs(
                inputs_embeds, hidden_states, tp_size - 1, tp_size
            )

    draft = Mistral5MTP.__new__(Mistral5MTP)
    torch.nn.Module.__init__(draft)
    draft.model = RankLocalModel()
    draft._draft_embeds = torch.empty_like(embeds)
    result = draft(input_ids, torch.arange(2), hidden, embeds if precomputed else None)
    expected_events = [] if precomputed else ["embedding collective"]
    assert events == [*expected_events, "compiled projection"]
    torch.testing.assert_close(result, hidden[:, -(16 // tp_size) :])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU graph")
def test_text_only_mtp_graph_replay_reads_updated_embeddings():
    class GraphModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.graph = torch.cuda.CUDAGraph()
            self.output = None

        def embed_input_ids(self, ids):
            return ids.float().unsqueeze(1).expand(-1, 8).contiguous()

        def forward(self, hidden_states, inputs_embeds):
            if self.output is None:
                with torch.cuda.graph(self.graph):
                    self.output = hidden_states + inputs_embeds
            self.graph.replay()
            return self.output

    draft = Mistral5MTP.__new__(Mistral5MTP)
    torch.nn.Module.__init__(draft)
    draft.model = GraphModel()
    draft._draft_embeds = torch.empty((4, 8), device="cuda")
    hidden = torch.ones((2, 8), device="cuda")
    positions = torch.arange(2, device="cuda")
    for ids in ([2, 3], [7, 11]):
        input_ids = torch.tensor(ids, device="cuda")
        out = draft(input_ids, positions, hidden)
        expected = hidden + input_ids[:, None]
        torch.testing.assert_close(out, expected)


def _require_exact_bf16_device():
    if not current_platform.is_rocm():
        pytest.skip("requires ROCm")
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.platforms.rocm import on_gfx950
    from vllm.utils.platform_utils import num_compute_units

    if not (
        on_gfx950() and num_compute_units() == 256 and rocm_aiter_ops.is_tgemm_enabled()
    ):
        pytest.skip("requires a 256-CU gfx950 with AITER linear enabled")


_EXACT_BF16_ROWS = (12, 16, 24, 32, 48, 64)


@pytest.mark.parametrize(
    ("n", "k", "rows"),
    [(768, 3072, m) for m in (4, *_EXACT_BF16_ROWS)]
    + [(3072, 768, m) for m in (4, *_EXACT_BF16_ROWS, *range(72, 129, 8))]
    + [(3072, 1536, m) for m in (4, 16, 48, 64)]
    + [(132, 3072, m) for m in _EXACT_BF16_ROWS],
)
def test_exact_bf16_linear_matches_rocm_gemm(n, k, rows):
    """The FlyDSL GEMMs must reproduce `rocm_unquantized_gemm_impl` bit for bit.

    It picks wvSplitK for 4 rows, wvSplitKrc for the `wvsplitkrc` configs and
    AITER's tuned hipBLASLt GEMM for the rest.
    """
    _require_exact_bf16_device()
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
    from vllm.models.mistral.mistral5.amd.flydsl_exact_bf16 import try_linear

    torch.manual_seed(0)
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    actual = try_linear(x, weight)
    assert actual is not None
    assert torch.equal(actual, rocm_unquantized_gemm_impl(x, weight))


@pytest.mark.parametrize(
    ("n", "d", "rows"),
    [(18432, 96, m) for m in (4, 16, 24, 32, 48, 64, *range(72, 129, 8))]
    + [(9216, 48, 4)],
)
def test_exact_bf16_gdp_projections_match_rocm_gemm(n, d, rows):
    """The fused GDP input projections must reproduce two separate
    `rocm_unquantized_gemm_impl` calls bit for bit."""
    _require_exact_bf16_device()
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
    from vllm.models.mistral.mistral5.amd.flydsl_exact_bf16 import try_gdp

    torch.manual_seed(0)
    x = torch.randn(rows, 3072, device="cuda", dtype=torch.bfloat16)
    qkv = torch.randn(n, 3072, device="cuda", dtype=torch.bfloat16) / 3072**0.5
    decay = torch.randn(d, 3072, device="cuda", dtype=torch.bfloat16) / 3072**0.5
    pair = try_gdp(x, qkv, decay)
    assert pair is not None
    assert torch.equal(pair[0], rocm_unquantized_gemm_impl(x, qkv))
    assert torch.equal(pair[1], rocm_unquantized_gemm_impl(x, decay))


def _on_gfx950() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


def _wide_reference(streams, update, extra, gates, readers, max_forget, eps, store):
    """FP32 write and reads with the fused kernels' rounding points.

    `store` is the dtype the written streams are kept in before the reads
    (None when they are not stored). Each reader is (read gates, norm weight).
    """
    write, retention = gates
    u = update.float() if extra is None else update.float() + extra.float()
    w = 2 * torch.sigmoid(write)
    r = 1 - max_forget * torch.sigmoid(-retention)
    new = streams.float().unflatten(-1, (3, -1)) * r[:, None] + u[:, None] * w[:, None]
    mixed_in = new if store in (None, torch.float32) else new.to(store).float()
    normed = []
    for read, weight in readers:
        mixed = torch.einsum("s,tsh->th", read, mixed_in).bfloat16().float()
        rms = torch.rsqrt(mixed.square().mean(-1, keepdim=True) + eps)
        normed.append(mixed * rms * weight.float())
    return new.flatten(-2), normed


@pytest.mark.skipif(not _on_gfx950(), reason="requires gfx950")
@pytest.mark.parametrize(
    ("pair", "ffn", "final"),
    [
        (False, False, False),
        (False, True, False),
        (False, False, True),
        (True, False, False),
    ],
)
@pytest.mark.parametrize("extra", [False, True])
@pytest.mark.parametrize("fp32_input", [False, True])
def test_fused_wide_residual_matches_fp32_reference(
    pair, ffn, final, extra, fp32_input
):
    """The fused write + read + RMSNorm kernels against the same math in FP32.

    Tolerances: streams kept in BF16 may differ by one BF16 ulp (the kernel
    rounds one FMA, the reference a product and a sum); FP32 streams by FP32
    ulps from the hardware exp2/rcp. The normed rows are BF16, and the mixed
    read is rounded to BF16 before RMSNorm, so a one-ulp flip there moves the
    output by one BF16 ulp: the BF16 rtol of `assert_close`.
    """
    from vllm.models.mistral.mistral5.amd import wide_residual_flydsl_gfx950  # noqa

    torch.manual_seed(0)
    rows, hidden, max_forget, eps = 37, 3072, 0.25, 1e-5
    dev = "cuda"
    streams = torch.randn(rows, 3 * hidden, device=dev)
    streams = streams if fp32_input else streams.bfloat16()
    update = torch.randn(rows, hidden, device=dev).bfloat16()
    shared = torch.randn_like(update) if extra else None
    write, retention, read, read2 = torch.randn(4, 3, device=dev)
    weight, weight2 = (1 + 0.1 * torch.randn(2, hidden, device=dev)).bfloat16()
    outputs = torch.ops.vllm.mistral5_wide_write_read_norm(
        streams,
        update,
        shared,
        write,
        retention,
        read,
        weight,
        max_forget,
        eps,
        read2 if pair else None,
        weight2 if pair else None,
        False,
        ffn,
        final,
    )

    store = None if final else torch.float32 if ffn else torch.bfloat16
    readers = [(torch.sigmoid(read), weight)]
    if pair:
        # The pair kernel rounds its read gates to BF16.
        readers.append((torch.sigmoid(read2), weight2))
        readers = [(g.bfloat16().float(), w) for g, w in readers]
    new, normed = _wide_reference(
        streams, update, shared, (write, retention), readers, max_forget, eps, store
    )
    if store is torch.float32:
        assert outputs[0].dtype == torch.float32
        torch.testing.assert_close(outputs[0], new, rtol=1e-5, atol=1e-5)
    elif store is torch.bfloat16:
        torch.testing.assert_close(
            outputs[0].float(), new.bfloat16().float(), rtol=2**-7, atol=1e-5
        )
    for actual, expected in zip(outputs[1:], normed):
        torch.testing.assert_close(actual.float(), expected, rtol=1.6e-2, atol=1e-3)


@pytest.mark.skipif(not _on_gfx950(), reason="requires gfx950")
@pytest.mark.parametrize("pair", [False, True])
def test_fused_wide_residual_mxfp8_matches_quantizer(pair):
    """The fused MXFP8 output is `mxfp8_e4m3_quantize` of the kernel's BF16 row."""
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.models.mistral.mistral5.amd import wide_residual_flydsl_gfx950  # noqa

    torch.manual_seed(0)
    rows, hidden = 37, 3072
    streams = torch.randn(rows, 3 * hidden, device="cuda").bfloat16()
    update = torch.randn(rows, hidden, device="cuda").bfloat16()
    write, retention, read, read2 = torch.randn(4, 3, device="cuda")
    weight = (1 + 0.1 * torch.randn(hidden, device="cuda")).bfloat16()
    shortcut = (read2, weight) if pair else (None, None)
    args = (streams, update, None, write, retention, read, weight, 0.25, 1e-5)
    plain = torch.ops.vllm.mistral5_wide_write_read_norm(
        *args, *shortcut, False, False, False
    )
    quant = torch.ops.vllm.mistral5_wide_write_read_norm(
        *args, *shortcut, True, False, False
    )
    q, scale = mxfp8_e4m3_quantize(plain[1])
    assert torch.equal(quant[0], plain[0])
    assert torch.equal(quant[-2].view(torch.uint8), q.view(torch.uint8))
    assert torch.equal(quant[-1], scale.view(torch.uint8))
    if pair:
        assert torch.equal(quant[1], plain[1]) and torch.equal(quant[2], plain[2])


@pytest.mark.skipif(not _on_gfx950(), reason="requires gfx950")
def test_fused_wide_residual_init_replicates_and_reads():
    from vllm.models.mistral.mistral5.amd import wide_residual_flydsl_gfx950  # noqa

    torch.manual_seed(0)
    x = torch.randn(37, 3072, device="cuda").bfloat16()
    read = torch.randn(3, device="cuda")
    weight = (1 + 0.1 * torch.randn(3072, device="cuda")).bfloat16()
    streams, normed = torch.ops.vllm.mistral5_wide_init_read_norm(x, read, weight, 1e-5)
    assert torch.equal(streams, x.repeat(1, 3))
    mixed = (x.float() * torch.sigmoid(read).sum()).bfloat16().float()
    expected = mixed * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + 1e-5)
    torch.testing.assert_close(
        normed.float(), expected * weight.float(), rtol=1.6e-2, atol=1e-3
    )


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm")
def test_tp2_full_table_embedding_matches_vocab_parallel_sum():
    """The full-table lookup equals the TP2 masked lookup plus all-reduce."""
    pytest.importorskip("flydsl")
    from vllm.models.mistral.mistral5.amd.tp2_embedding_gfx950 import K, V, lookup

    gen = torch.Generator(device="cuda").manual_seed(0)
    table = torch.randn((V, K), generator=gen, device="cuda").bfloat16()
    table[7, ::3] = -0.0
    ids = torch.randint(0, V, (257,), generator=gen, device="cuda", dtype=torch.int32)
    ids[:4] = torch.tensor([7, -1, V, V - 1], dtype=torch.int32)

    # Each rank's masked half is the row or +0, so the sum maps -0 to +0.
    ok = (ids >= 0) & (ids < V)
    rows = table[ids.clamp(0, V - 1).long()] * ok[:, None]
    expected = rows + torch.zeros_like(rows)
    out = lookup(ids, table)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not _on_gfx950(), reason="requires gfx950")
@pytest.mark.parametrize("rows", [1, 16, 33, 72, 128])
@pytest.mark.parametrize("n", [4096, 12288])
def test_fused_w1_relu2_mxfp8_matches_unfused(rows, n):
    """W1 with the ReLU2 + MXFP8 epilogue against AITER's GEMM, the clamped
    ReLU2 and `mxfp8_e4m3_quantize`. The GEMM is the same; only the tanh may
    differ in its last bit, which can move a code by one E4M3 step."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        dequant_mxfp8_to_bf16,
        mxfp8_e4m3_quantize,
    )
    from vllm.models.mistral.mistral5.amd.mlp import clamped_relu2
    from vllm.models.mistral.mistral5.amd.mxfp8_relu2_gfx950 import run

    torch.manual_seed(0)
    x, xs = mxfp8_e4m3_quantize(torch.randn(rows, 3072, device="cuda").bfloat16())
    w, ws = mxfp8_e4m3_quantize((0.05 * torch.randn(n, 3072, device="cuda")).bfloat16())
    w = rocm_aiter_ops.shuffle_weight(w)
    ws = ws.view(torch.float8_e8m0fnu)
    q, s = run(x, w, xs.view(torch.uint8), ws)
    up = rocm_aiter_ops.gemm_a8w8_blockscale_bpreshuffle(
        x, w, xs.view(torch.float8_e8m0fnu), ws, torch.bfloat16
    )
    ref_q, ref_s = mxfp8_e4m3_quantize(clamped_relu2(up, 16.0))
    same = (q.view(torch.uint8) == ref_q.view(torch.uint8)).float().mean()
    assert same > 0.999
    torch.testing.assert_close(
        dequant_mxfp8_to_bf16(q, s),
        dequant_mxfp8_to_bf16(ref_q, ref_s),
        atol=0.0,
        rtol=0.13,
    )


@pytest.mark.parametrize("rows", [40, 64, 72, 128])
@pytest.mark.parametrize("shape", [(3072, 1536), (3072, 768), (768, 3072), (132, 3072)])
def test_dense_prefetch_bf16_matches_incumbent(rows, shape):
    """The prefetching BF16 GEMMs give the bits of the GEMMs they replace."""
    _require_exact_bf16_device()
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
    from vllm.models.mistral.mistral5.amd.dense_prefetch_gfx950 import try_bf16

    torch.manual_seed(0)
    n, k = shape
    x = torch.randn(rows, k, device="cuda").bfloat16()
    w = (0.05 * torch.randn(n, k, device="cuda")).bfloat16()
    out = try_bf16(x, w)
    if out is None:
        pytest.skip("this shape keeps its kernel")
    assert torch.equal(out, rocm_unquantized_gemm_impl(x, w))


@pytest.mark.parametrize("rows", [40, 64, 72, 128])
@pytest.mark.parametrize("shape", [(3072, 4096), (4096, 3072), (12288, 3072)])
def test_dense_prefetch_mxfp8_matches_incumbent(rows, shape):
    """The prefetching MXFP8 GEMMs give the bits of AITER's GEMM, and with the
    ReLU2 epilogue those of the fused W1 kernel."""
    _require_exact_bf16_device()
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.models.mistral.mistral5.amd.dense_prefetch_gfx950 import (
        try_mxfp8,
        try_mxfp8_relu2,
    )
    from vllm.models.mistral.mistral5.amd.mxfp8_relu2_gfx950 import run

    torch.manual_seed(0)
    n, k = shape
    x, xs = mxfp8_e4m3_quantize(torch.randn(rows, k, device="cuda").bfloat16())
    w, ws = mxfp8_e4m3_quantize((0.05 * torch.randn(n, k, device="cuda")).bfloat16())
    w = rocm_aiter_ops.shuffle_weight(w)
    xs, ws = xs.view(torch.uint8), ws.view(torch.float8_e8m0fnu)
    if n == 3072:
        ref = rocm_aiter_ops.gemm_a8w8_blockscale_bpreshuffle(
            x, w, xs.view(torch.float8_e8m0fnu), ws, torch.bfloat16
        )
        assert torch.equal(try_mxfp8(x, w, xs, ws), ref)
    else:
        q, s = try_mxfp8_relu2(x, w, xs, ws)
        ref_q, ref_s = run(x, w, xs, ws)
        assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))
        assert torch.equal(s, ref_s)


@pytest.mark.skipif(not _on_gfx950(), reason="requires gfx950")
@pytest.mark.parametrize("extra", [False, True])
@pytest.mark.parametrize("quant", [False, True])
def test_deferred_wide_write_matches_fp32_streams(extra, quant):
    """The FFN read that stores no streams, then the read that repeats its
    write, give the bits of the FP32-stream FFN write and the read after it."""
    from vllm.models.mistral.mistral5.amd import (  # noqa: F401
        wide_residual_defer_gfx950,
        wide_residual_flydsl_gfx950,
    )

    torch.manual_seed(0)
    rows, hidden, max_forget, eps = 37, 3072, 0.25, 1e-5
    streams = torch.randn(rows, 3 * hidden, device="cuda").bfloat16()
    u0, u1 = torch.randn(2, rows, hidden, device="cuda").bfloat16()
    shared = torch.randn_like(u1) if extra else None
    w0, r0, g0, w1, r1, g1 = torch.randn(6, 3, device="cuda")
    n0, n1 = (1 + 0.1 * torch.randn(2, hidden, device="cuda")).bfloat16()
    op = torch.ops.vllm.mistral5_wide_write_read_norm
    first = op(streams, u0, None, w0, r0, g0, n0, max_forget, eps, None, None,
               quant, True, False)  # fmt: skip
    second = op(first[0], u1, shared, w1, r1, g1, n1, max_forget, eps, None, None,
                quant, False, False)  # fmt: skip
    peek = torch.ops.vllm.mistral5_wide_peek_norm(
        streams, u0, w0, r0, g0, n0, max_forget, eps, quant
    )
    read = torch.ops.vllm.mistral5_wide_prior_write_read_norm(
        streams, u0, w0, r0, u1, shared, w1, r1, g1, n1, max_forget, eps,
        None, None, quant, False,
    )  # fmt: skip
    for actual, expected in zip(peek, first[1:]):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert len(read) == len(second)
    for actual, expected in zip(read, second):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize(
    ("world", "tp", "spec_tokens", "cache", "expected"),
    [
        (1, 1, 3, "fp8_ds_mla", "tp1"),
        (1, 1, 1, "fp8_ds_mla", "tp1"),
        (2, 2, 3, "bfloat16", "tp2"),
        (2, 2, 3, "fp8_ds_mla", None),
        (2, 2, 1, "bfloat16", None),
        (4, 4, 3, "bfloat16", None),
    ],
)
def test_mtp_serving_mode_covers_measured_configs(
    world, tp, spec_tokens, cache, expected
):
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(method="mtp"),
        parallel_config=SimpleNamespace(
            world_size_across_dp=world, tensor_parallel_size=tp
        ),
        num_scheduled_spec_tokens=spec_tokens,
        cache_config=SimpleNamespace(cache_dtype=cache),
    )
    assert mtp_serving_mode(config) == expected
    config.speculative_config = None
    assert mtp_serving_mode(config) is None


def test_gfx950_serving_warmup_batches():
    from vllm.model_executor.warmup import mistral5_gfx950_warmup as warmup

    mtp3 = warmup.tp1_batches(max_num_reqs=128, spec_tokens=3)
    assert [n for n, _, _ in mtp3] == list(range(1, 17))
    assert mtp3[0] == (1, 513, 8192) and mtp3[15] == (16, 8192, 8)
    mtp1 = warmup.tp1_batches(max_num_reqs=128, spec_tokens=1)
    assert [n for n, _, _ in mtp1] == list(range(1, 65))
    assert mtp1[16] == (17, 12288, 8)
    assert len(warmup.tp1_batches(max_num_reqs=4, spec_tokens=1)) == 3
    tp2 = warmup.tp2_batches()
    assert all(n == 0 and context == 0 for n, _, context in tp2[5:])


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="warmup synchronizes on the accelerator",
)
@pytest.mark.parametrize(("num_decodes", "context"), [(0, 0), (2, 40), (3, 8)])
def test_gfx950_serving_warmup_mixed_step(num_decodes, context):
    """Each decode request has its own prompt, blocks and full verify window."""
    from tests.v1.worker.test_gpu_warmup_blocks import (
        NUM_SPEC_STEPS,
        _assert_covers_lookahead,
        _attention_group,
        _make_runner,
        _StepRecorder,
    )
    from vllm.model_executor.warmup import mistral5_gfx950_warmup as warmup

    recorder = _StepRecorder()
    outputs = []

    def execute_model(scheduler_output) -> None:
        outputs.append(scheduler_output)
        recorder.execute_model(scheduler_output)

    worker = SimpleNamespace(
        model_runner=_make_runner([_attention_group()], NUM_SPEC_STEPS),
        execute_model=execute_model,
        sample_tokens=recorder.sample_tokens,
    )
    assert warmup._mixed_step(worker, "_test", num_decodes, 100, context)

    mixed = outputs[-2]
    if num_decodes:
        assert outputs[0].total_num_scheduled_tokens == context * num_decodes
    decode_ids = mixed.scheduled_cached_reqs.req_ids
    assert len(set(decode_ids)) == num_decodes
    for req_id in decode_ids:
        assert mixed.num_scheduled_tokens[req_id] == NUM_SPEC_STEPS + 1
        assert mixed.scheduled_spec_decode_tokens[req_id] == [0] * NUM_SPEC_STEPS
    assert mixed.total_num_scheduled_tokens == 100 + num_decodes * (NUM_SPEC_STEPS + 1)
    assert outputs[-1].finished_req_ids == set(mixed.num_scheduled_tokens)
    _assert_covers_lookahead(recorder.steps, NUM_SPEC_STEPS)
