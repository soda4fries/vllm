# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend isolation and wide residual behavior for Mistral 5."""

import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm.models.mistral.mistral5.amd import verify_device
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


def _mock_rocm_arch(monkeypatch, arch: str) -> None:
    monkeypatch.setitem(
        sys.modules,
        "vllm.platforms.rocm",
        SimpleNamespace(
            on_gfx950=lambda: arch == "gfx950",
            on_gfx1151=lambda: arch == "gfx1151",
            on_gfx1201=lambda: arch == "gfx1201",
        ),
    )


@pytest.fixture(params=["gfx950", "gfx1151", "gfx1201"])
def rocm_mistral5_config(monkeypatch, request):
    _mock_rocm_arch(monkeypatch, request.param)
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


def test_amd_config_rejects_other_archs(rocm_mistral5_config, monkeypatch):
    _mock_rocm_arch(monkeypatch, "gfx942")
    with pytest.raises(NotImplementedError, match="gfx950, gfx1151 or gfx1201"):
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


@pytest.mark.parametrize("write_mode", [0, 1, 2])
@torch.inference_mode()
def test_gfx1151_fused_wide_residual_step_matches_torch(write_mode: int):
    if not current_platform.is_rocm():
        pytest.skip("requires ROCm")
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        pytest.skip("requires gfx1151")
    from vllm.models.mistral.mistral5.amd.wide_residual_flydsl_gfx1151 import (
        wide_residual_step,
    )

    torch.manual_seed(0)
    rows, hidden, eps = 37, 3072, 1e-5

    def connection():
        conn = WideResidualConnection(num_residuals=3, max_forget=0.25).cuda()
        for logit in (conn.read_logit, conn.write_logit, conn.retention_logit):
            logit.copy_(torch.randn(3))
        return conn

    def update():
        return torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)

    conn1, conn2, read0, read1 = connection(), connection(), connection(), connection()
    u1, u2, u2_extra = update(), update(), update()
    w0, w1 = (
        torch.randn(hidden, device="cuda", dtype=torch.bfloat16) for _ in range(2)
    )
    streams = torch.randn(rows, 3 * hidden, device="cuda", dtype=torch.bfloat16)

    expected = streams.float()
    if write_mode >= 1:
        expected = conn1.write(expected, u1.float())
    if write_mode == 2:
        expected = conn2.write(expected, u2.float() + u2_extra.float())

    def read_normed(conn, weight):
        mixed = conn.read(expected)
        return mixed * (mixed.square().mean(-1, keepdim=True) + eps).rsqrt() * weight

    pending = [None] * 7
    if write_mode >= 1:
        pending[:3] = u1, conn1.write_logit, conn1.retention_logit
    if write_mode == 2:
        pending[3:] = u2, u2_extra, conn2.write_logit, conn2.retention_logit
    new_streams, out0, out1 = wide_residual_step(
        streams,
        *pending,
        read0.read_logit,
        w0,
        read1.read_logit,
        w1,
        write_mode,
        write_mode > 0,
        True,
        0.25,
        eps,
        eps,
    )
    if write_mode:
        torch.testing.assert_close(new_streams.float(), expected, atol=0.05, rtol=0.02)
    for out, conn, weight in ((out0, read0, w0), (out1, read1, w1)):
        torch.testing.assert_close(
            out.float(), read_normed(conn, weight.float()), atol=0.05, rtol=0.02
        )


def _bf16_weight(rows: int, k: int, stride: int, device: str) -> torch.Tensor:
    w = torch.randn(rows, stride, device=device).mul_(0.02).bfloat16()[:, :k]
    # Escaped blocks: an exponent span above 15, and an Inf/NaN exponent.
    w[0, :64] = torch.logspace(-30, 0, 64, base=2.0).bfloat16()
    w[1, 64] = float("inf")
    return w


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_packed_bf16_roundtrip(device: str):
    from vllm.models.mistral.mistral5.amd.packed_bf16_gfx1151 import decode, encode

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    torch.manual_seed(0)
    w = _bf16_weight(96, 3072, 3136, device)
    p0, e = encode(w)
    assert (e == 255).any() and (e != 255).any()
    assert torch.equal(decode(w, p0, e).view(torch.int16), w.view(torch.int16))


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm")
@pytest.mark.parametrize(
    ("rows", "k", "stride"),
    [(18432, 3072, 3136), (3072, 1536, 1536), (3072, 768, 768), (768, 3072, 3136)],
)
@torch.inference_mode()
def test_gfx1151_packed_bf16_gemms_match_dense(rows: int, k: int, stride: int):
    """The packed copy gives wvSplitK's and hipBLASLt's bits."""
    from vllm import _custom_ops as ops
    from vllm.models.mistral.mistral5.amd import packed_bf16_gfx1151 as packed
    from vllm.models.mistral.mistral5.amd.packed_bf16_kernels_gfx1151 import (
        packed_gemm,
    )
    from vllm.utils.platform_utils import num_compute_units

    if not current_platform.is_device_capability((11, 5)):
        pytest.skip("requires gfx1151")
    torch.manual_seed(0)
    w = _bf16_weight(rows, k, stride, "cuda")
    w[1, 64] = 0  # no Inf in the products
    p0, e = packed.encode(w)
    esc = packed._escapes(w)
    x = torch.randn(48, k, device="cuda").bfloat16()
    for m in range(1, 6):
        expected = ops.wvSplitK(w, x[:m], num_compute_units())
        assert torch.equal(packed_gemm(x[:m], p0, e, esc, split_k=True), expected)
    for m in packed._WMMA_ROWS.get((rows, k, stride), ()):
        expected = torch.nn.functional.linear(x[:m], w)
        assert torch.equal(packed_gemm(x[:m], p0, e, esc, split_k=False), expected)


def _require_rdna():
    if not current_platform.is_rocm():
        pytest.skip("requires gfx1151 or gfx1201")
    from vllm.platforms.rocm import on_gfx1151, on_gfx1201

    if not (on_gfx1151() or on_gfx1201()):
        pytest.skip("requires gfx1151 or gfx1201")


@pytest.mark.parametrize("width", [768, 3072])
@pytest.mark.parametrize("rows", [1, 5, 16, 48])
@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_rdna_draft_exact_norm_matches_native(width, rows, residual, weight_dtype):
    """The single-launch draft RMSNorm gives the native op's bits."""
    _require_rdna()
    from vllm import ir
    from vllm.models.mistral.mistral5.amd.mtp_exact_rdna import rms_norm_exact

    torch.manual_seed(0)
    x = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
    r = torch.randn_like(x) if residual else None
    w = torch.randn(width, device="cuda").to(weight_dtype)
    if r is None:
        expected = ir.ops.rms_norm.impls["native"].impl_fn(x, w, 1e-6)
    else:
        expected = ir.ops.fused_add_rms_norm.impls["native"].impl_fn(x, r, w, 1e-6)
    actual = rms_norm_exact(x, w, 1e-6, r)
    if r is None:
        assert torch.equal(actual, expected)
    else:
        assert torch.equal(actual[0], expected[0])
        assert torch.equal(actual[1], expected[1])


@torch.inference_mode()
def test_rdna_draft_exact_norm_keeps_full_batch_rows():
    """Selected rows under batch_rows match the same rows of the full batch."""
    _require_rdna()
    from vllm.platforms.rocm import on_gfx1201

    if not on_gfx1201():
        pytest.skip("requires gfx1201")
    from vllm.models.mistral.mistral5.amd.mtp_exact_rdna import (
        batch_rows,
        rms_norm_exact,
    )

    torch.manual_seed(0)
    x = torch.randn(40, 3072, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(3072, device="cuda", dtype=torch.bfloat16)
    full = rms_norm_exact(x, w, 1e-6)
    rows = torch.tensor([3, 17, 39], device="cuda")
    with batch_rows(x.shape[0]):
        part = rms_norm_exact(x.index_select(0, rows), w, 1e-6)
    assert torch.equal(part, full.index_select(0, rows))


@torch.inference_mode()
def test_rdna_draft_exact_activation_matches_native():
    _require_rdna()
    from vllm.models.mistral.mistral5.amd.mlp import clamped_relu2
    from vllm.models.mistral.mistral5.amd.mtp_exact_rdna import clamped_relu2_exact

    torch.manual_seed(0)
    x = torch.randn(48, 4096, device="cuda", dtype=torch.bfloat16) * 20
    assert torch.equal(clamped_relu2_exact(x, 16.0), clamped_relu2(x, 16.0))


def test_gfx1201_draft_vocab_loads_and_expands(tmp_path):
    """The shipped proposal vocabulary splits equally across TP2, other files
    are rejected, and expanded logits keep token IDs with -inf elsewhere."""
    from vllm.models.mistral.mistral5.amd import draft_vocab_gfx1201 as vocab

    ids = vocab.load_draft_vocab(vocab.VOCAB_PATH, 262144)
    assert ids.numel() == 65536
    assert ids[32767] < 131072 <= ids[32768]
    other = tmp_path / "vocab.json"
    other.write_text("[0, 1]")
    with pytest.raises(ValueError):
        vocab.load_draft_vocab(other, 262144)

    logits = torch.randn(3, ids.numel())
    full = vocab.expand_draft_logits(logits, ids, 262144)
    assert torch.equal(full[:, ids], logits)
    assert torch.equal(full.argmax(-1), ids[logits.argmax(-1)])
    mask = torch.ones(262144, dtype=torch.bool)
    mask[ids] = False
    assert torch.isneginf(full[:, mask]).all()


@pytest.mark.parametrize(("depth", "widest"), [(1, 16), (3, 4)])
def test_gfx1151_warmup_drain_covers_verify_widths(depth: int, widest: int):
    from vllm.models.mistral.mistral5.amd.warmup_gfx1151 import _drain_steps

    steps = _drain_steps(depth)
    assert len(steps[0]) == widest and steps[-1] == [False]
    for n in range(1, widest + 1):
        assert [True] * n in steps and [False] * n in steps
        if depth == 1 and n > 1:
            assert [True] * (n - 1) + [False] in steps
