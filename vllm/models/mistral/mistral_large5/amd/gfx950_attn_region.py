# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fewer launches for the sparse attention front of small decode batches.

The front runs the qkv projection, the index query and key projections with
their layer norms, and both cache writes. Most of these launches do not depend
on each other. gfx950_attn_region_fly runs the same arithmetic in two launches,
and the index scorer below quantizes its own queries.
"""

import functools
from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.compilation.breakable_cudagraph import (
    BreakableCUDAGraphCapture,
    eager_break_during_capture,
)
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)

from .rdna_decode import GFX950
from .sparse_mqa_fp8_cache import _pow2_scale

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata

    from .sparse_mqa import MistralSparseMQAAttention

logger = init_logger(__name__)

INDEX_HEADS, INDEX_DIM, TOPK = 4, 128, 2048
INDEX_K = INDEX_DIM + INDEX_HEADS
KEY_ROWS = 4  # the pinned XBLOCK of Inductor's index key LayerNorm
TOPK_ROWS = 8  # as measured


@triton.jit
def _welford(mean_1, m2_1, weight_1, mean_2, m2_2, weight_2):
    # triton_helpers.welford_combine with the contractions spelled out.
    delta = tl.where(mean_1 == mean_2, 0.0, mean_2 - mean_1)
    weight = weight_1 + weight_2
    share = tl.where(weight == 0.0, 0.0, weight_2 / weight)
    return (
        mean_1 + delta * share,
        tl.fma(share, weight_1 * (delta * delta), m2_1 + m2_2),
        weight,
    )


@triton.jit
def _welford_fma(mean_1, m2_1, weight_1, mean_2, m2_2, weight_2):
    _, m2, weight = _welford(mean_1, m2_1, weight_1, mean_2, m2_2, weight_2)
    delta = tl.where(mean_1 == mean_2, 0.0, mean_2 - mean_1)
    share = tl.where(weight == 0.0, 0.0, weight_2 / weight)
    return tl.fma(delta, share, mean_1), m2, weight


@triton.jit
def _query_norm(X, Weight, Bias, Out, K: tl.constexpr, MEAN_FMA: tl.constexpr):
    """Inductor's kernel for the index query LayerNorm, for any row count.

    Its pinned eight warps and one 4096-wide block fix the reduction tree.
    Launch without FP fusion: LLVM's contractions are explicit here.
    """
    row = tl.program_id(0)
    cols = tl.arange(0, 4096)[None, :]
    live = cols < K
    x = tl.load(X + row * K + cols, live, other=0.0).to(tl.float32)
    leaves = (
        tl.where(live, x, 0.0),
        tl.zeros([1, 4096], tl.float32),
        tl.where(live, 1.0, 0.0),
    )
    if MEAN_FMA:
        mean, m2, _ = tl.reduce(leaves, 1, _welford_fma)
    else:
        mean, m2, _ = tl.reduce(leaves, 1, _welford)
    scaled = (x - mean[:, None]) * tl.rsqrt(m2[:, None] / 3072.0 + 1e-06)
    weight = tl.load(Weight + cols, live, other=0.0).to(tl.float32)
    bias = tl.load(Bias + cols, live, other=0.0).to(tl.float32)
    tl.store(Out + row * K + cols, tl.fma(scaled, weight, bias), live)


@triton.jit
def _key_norm(K, Weight, Bias, Out, m, ROWS: tl.constexpr, STRIDE: tl.constexpr):
    """Inductor's kernel for the index key LayerNorm. ROWS is its pinned XBLOCK."""
    rows = (tl.program_id(0) * ROWS + tl.arange(0, ROWS))[:, None]
    cols = tl.arange(0, 128)[None, :]
    live = rows < m
    k = tl.load(K + rows * STRIDE + cols, live, other=0.0).to(tl.float32)
    mean = tl.sum(tl.where(live, k, 0), 1)[:, None] / 128.0
    delta = k - mean
    var = tl.sum(tl.where(live, delta * delta, 0), 1)[:, None]
    scaled = delta * tl.rsqrt(var / 128.0 + 1e-06)
    weight = tl.load(Weight + cols).to(tl.float32)
    bias = tl.load(Bias + cols).to(tl.float32)
    tl.store(Out + rows * 128 + cols, scaled * weight + bias, live)


@triton.jit
def _index_logits(
    Q,
    Weights,
    Keys,
    KeyScales,
    Lens,
    Table,
    Logits,
    weight_scale,
    floor,
    q_stride,
    w_stride,
    block_stride,
    scale_stride,
    scale_offset,
    table_stride,
    logits_stride,
    max_blocks,
    max_model_len,
    HEADS: tl.constexpr,
    PADDED: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    TILE: tl.constexpr,
    SPLITS: tl.constexpr,
    NEXT_N: tl.constexpr,
    CTX_PER_ROW: tl.constexpr,
):
    """rocm_aiter_mla_sparse._fp8_paged_mqa_logits_decode_kernel on BF16 queries.

    The query quantization of indexer._quantize_q runs in every program.
    """
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    b = row // NEXT_N
    n = row % NEXT_N
    if CTX_PER_ROW:  # noqa: SIM108 - specialize on a constexpr
        seq_len = tl.load(Lens + row)
    else:
        seq_len = tl.load(Lens + b) - NEXT_N + n + 1
    seq_len = tl.minimum(tl.maximum(seq_len, 0), max_model_len)

    h = tl.arange(0, PADDED)
    d = tl.arange(0, D)
    real = h < HEADS
    q = tl.load(
        Q + row * q_stride + h[:, None] * D + d[None, :], real[:, None], other=0
    ).to(tl.float32)
    scale, inv = _pow2_scale(tl.max(tl.abs(q), 1), floor, 448.0)
    q = tl.clamp(q * inv[:, None], -448.0, 448.0).to(tl.float8e4nv)
    w = tl.load(Weights + row * w_stride + h, real, other=0).to(tl.float32)
    w = w * (scale * weight_scale)

    offsets = tl.arange(0, TILE)
    for start in tl.range(split * TILE, seq_len, SPLITS * TILE):
        pos = start + offsets
        logical = start // PAGE
        in_table = logical < max_blocks
        live = (pos < seq_len) & in_table
        page = tl.load(Table + b * table_stride + logical, mask=in_table, other=0).to(
            tl.int64
        )
        slot = pos - logical * PAGE
        keys = tl.load(
            Keys + page * block_stride + slot[:, None] * D + d[None, :],
            mask=live[:, None],
            other=0.0,
        )
        key_scale = tl.load(
            KeyScales + page * scale_stride + scale_offset + slot, mask=live, other=0.0
        )
        s = tl.maximum(tl.dot(keys, tl.trans(q)), 0.0)
        s = tl.sum(s * w[None, :], axis=1) * key_scale
        tl.store(Logits + row * logits_stride + pos, s, mask=live)


def query_norm(x, weight, bias, mean_fma):
    out = torch.empty_like(x)
    _query_norm[(x.shape[0],)](
        x,
        weight,
        bias,
        out,
        K=x.shape[1],
        MEAN_FMA=mean_fma,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return out


def key_norm(k, weight, bias):
    rows = k.shape[0]
    out = k.new_empty((rows, INDEX_DIM))
    _key_norm[(triton.cdiv(rows, KEY_ROWS),)](
        k,
        weight,
        bias,
        out,
        rows,
        ROWS=KEY_ROWS,
        STRIDE=k.stride(0),
        num_warps=1,
    )
    return out


def index_logits(q, weights, index_cache, lens, table, logits, weight_scale, floor):
    """Score every cached key of each row for the stable top-k."""
    rows, page = q.shape[0], index_cache.shape[1]
    flat = index_cache.reshape(index_cache.shape[0], -1)
    keys, scales = flat.view(torch.float8_e4m3fn), flat.view(torch.float32)
    batch = table.shape[0]
    next_n = rows // batch
    splits = logits_splits(rows, logits.shape[1])
    _index_logits[(rows, splits)](
        q,
        weights,
        keys,
        scales,
        lens,
        table,
        logits,
        weight_scale,
        floor,
        q.stride(0),
        weights.stride(0),
        keys.stride(0),
        scales.stride(0),
        page * INDEX_DIM // 4,
        table.stride(0),
        logits.stride(0),
        table.shape[1],
        logits.shape[1],
        HEADS=INDEX_HEADS,
        PADDED=16,
        D=INDEX_DIM,
        PAGE=page,
        TILE=64,
        SPLITS=splits,
        NEXT_N=next_n,
        CTX_PER_ROW=not (next_n > 1 and lens.numel() == batch),
        num_warps=4,
        num_stages=2,
    )


def logits_splits(rows, width):
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import _decode_cu_count

    return max(1, min(_decode_cu_count(), triton.cdiv(width, 64), 1024 // rows))


def register(
    vllm_config: VllmConfig, attn: "MistralSparseMQAAttention", prefix: str
) -> str | None:
    """Name of `attn` in the forward context, or None to keep the served graph."""
    indexer, parallel = attn.indexer, vllm_config.parallel_config
    if not (
        envs.VLLM_ROCM_ML5_MI_REGION_ATTN
        and envs.VLLM_ROCM_ML5_PIN_INDUCTOR_CONFIGS
        and GFX950
        and parallel.world_size_across_dp == parallel.tensor_parallel_size <= 2
        and parallel.prefill_context_parallel_size == 1
        and indexer is not None
        and indexer.indexer_op is not None
        and (indexer.n_heads, indexer.head_dim) == (INDEX_HEADS, INDEX_DIM)
        and (indexer.topk_tokens, indexer.n_heads_padded) == (TOPK, 16)
        and attn.attn.impl.octave_fmt is None
        and attn.q_size == 4096 // parallel.tensor_parallel_size
        and attn.kv_size == attn.v_size == 256
    ):
        return None
    # AITER's tuned kernels for the narrower TP2 projection are matched to 8 rows.
    attn.region_rows = 32 if parallel.tensor_parallel_size == 1 else 8
    # Inductor compiles the index query LayerNorm once per model. Where Triton
    # bounds the input storage to 32 bits, LLVM leaves the running mean
    # uncontracted: in the TP1 drafter and in the TP2 target.
    drafter = vllm_config.model_config.architecture == "MistralLarge5MTP"
    attn.region_tp2_drafter = drafter and parallel.tensor_parallel_size == 2
    attn.region_mean_fma = drafter == (parallel.tensor_parallel_size == 2)
    name = f"{prefix}.region"
    compilation = vllm_config.compilation_config
    compilation.static_forward_context[name] = attn
    # The top-k selection reads host metadata, so prefill graphs must break there.
    split = "vllm::ml5_attn_index"
    if compilation.splitting_ops and split not in compilation.splitting_ops:
        compilation.splitting_ops.append(split)
    return name


def supported(attn, hidden_states, normed) -> bool:
    if isinstance(hidden_states, QuantizedActivation):
        inputs = (
            isinstance(normed, torch.Tensor)
            and hidden_states.quant_key == kMxfp8Dynamic
        )
    else:
        # The TP2 drafter quantizes here. Eager layer norms round differently.
        inputs = (
            attn.region_tp2_drafter
            and normed is None
            and hidden_states.dtype == torch.bfloat16
            and torch.compiler.is_compiling()
        )
    return (
        inputs
        and _is_aiter_mx8(attn.qkv_proj)
        and _is_aiter_mx8(attn.indexer.wq_b)
        and attn.indexer.wk_weights_proj.weight.dtype == torch.bfloat16
    )


def _is_aiter_mx8(layer) -> bool:
    """Whether the weights are preshuffled for AITER's FlyDSL GEMM."""
    from vllm.model_executor.kernels.linear.mxfp8.aiter import (
        AiterFlyDSLMxfp8LinearKernel,
    )

    kernel = getattr(getattr(layer, "scheme", None), "ocp_mx_linear", None)
    kernel = kernel or getattr(layer.quant_method, "kernel", None)
    return isinstance(kernel, AiterFlyDSLMxfp8LinearKernel)


def run(
    attn,
    hidden_states: torch.Tensor | QuantizedActivation,
    normed: torch.Tensor | None,
):
    """Project qkv, store the index keys and select the top-k keys."""
    if isinstance(hidden_states, QuantizedActivation):
        data, scale = hidden_states.data, hidden_states.scale
    else:
        normed = hidden_states
        data, scale = mxfp8_e4m3_quantize(hidden_states)
    indexer, name = attn.indexer, _encode_layer_name(attn.region_name)
    topk = indexer.topk_indices_buffer
    qkv, query, key = torch.ops.vllm.ml5_attn_front(
        data,
        scale,
        normed,
        indexer.k_cache.kv_cache,
        topk,
        attn.q_size + attn.kv_size + attn.v_size,
        name,
    )
    torch.ops.vllm.ml5_attn_index(normed, query, key, topk, name)
    return qkv


def _index_metadata(ctx, attn) -> "DeepseekV32IndexerMetadata":
    # register() requires the FP8 indexer, which supplies this metadata type.
    return ctx.attn_metadata[attn.indexer.k_cache.prefix]


def _bundled(attn, rows: int) -> bool:
    """Both ops of a forward must agree, so this reads only shared metadata."""
    ctx = get_forward_context()
    if (
        not 0 < rows <= attn.region_rows
        or rows == 16  # AITER's tuned split there has another order
        or not isinstance(ctx.attn_metadata, dict)
        or ctx.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE
        or BreakableCUDAGraphCapture.is_active()
    ):
        return False
    index = _index_metadata(ctx, attn)
    decode = index.decode
    return (
        index.num_prefills == 0
        and decode is not None
        and not decode.requires_padding
        and index.num_decode_tokens == index.slot_mapping.numel() == rows
        and decode.seq_lens.numel() == rows
        and _attention(attn)[1].numel() == rows
    )


@functools.cache
def _report(rows: int, capturing: bool) -> None:
    logger.info("ML5 attention region M%d capture=%s", rows, capturing)


def _attention(attn):
    from vllm.model_executor.layers.attention.attention import get_attention_context

    _, _, cache, slots = get_attention_context(attn.attn.layer_name)
    return cache[:, 0], slots


def _mx8(x, scale, layer):
    from vllm._aiter_ops import rocm_aiter_ops

    return rocm_aiter_ops.gemm_a8w8_blockscale_bpreshuffle(
        x,
        layer.weight,
        scale.view(layer.weight_scale.dtype),
        layer.weight_scale,
        torch.bfloat16,
    )


def _front(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    x: torch.Tensor,
    index_cache: torch.Tensor,
    topk: torch.Tensor,
    width: int,
    name: LayerNameType,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from .indexer import _indexer_k_cache_write

    attn = get_forward_context().no_compile_layers[_resolve_layer_name(name)]
    indexer = attn.indexer
    wq, wk = indexer.wq_b, indexer.wk_weights_proj.weight
    q_norm = indexer.q_input_norm.weight, indexer.q_input_norm.bias
    k_norm = indexer.k_norm.weight, indexer.k_norm.bias
    if not _bundled(attn, x.shape[0]):
        query = _mx8(
            *mxfp8_e4m3_quantize(query_norm(x, *q_norm, attn.region_mean_fma)), wq
        )
        key = rocm_unquantized_gemm_impl(x, wk)
        _indexer_k_cache_write(
            key_norm(key, *k_norm),
            index_cache,
            indexer.k_cache.prefix,
            indexer.k_amax_floor,
        )
        return _mx8(x_q, x_scale, attn.qkv_proj), query, key

    from .gfx950_attn_region_fly import KEY_ROWS as BUNDLED_KEY_ROWS
    from .gfx950_attn_region_fly import project, store

    _report(x.shape[0], torch.cuda.is_current_stream_capturing())
    qkv_proj, impl = attn.qkv_proj, attn.attn.impl
    qkv, key, *query = project(
        x_q,
        x_scale,
        x,
        (qkv_proj.weight, qkv_proj.weight_scale),
        wk,
        q_norm,
        topk,
        attn.region_mean_fma,
    )
    if x.shape[0] > BUNDLED_KEY_ROWS:
        key = rocm_unquantized_gemm_impl(x, wk)
    query = store(
        query,
        (wq.weight, wq.weight_scale),
        key,
        k_norm,
        index_cache,
        _index_metadata(get_forward_context(), attn).slot_mapping,
        qkv,
        *_attention(attn),
        (indexer.k_amax_floor, impl.fp8_kv_cache_scale_floor if impl.is_fp8 else 0.0),
    )
    impl.kv_cache_written = True
    return qkv, query, key


def _front_fake(x_q, x_scale, x, index_cache, topk, width, name):
    return tuple(x.new_empty((x.shape[0], n)) for n in (width, 512, INDEX_K))


@eager_break_during_capture
def _index(
    x: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    topk: torch.Tensor,
    name: LayerNameType,
) -> None:
    from .indexer import _indexer_q_quant_scale

    ctx, rows = get_forward_context(), x.shape[0]
    attn = ctx.no_compile_layers[_resolve_layer_name(name)]
    indexer = attn.indexer
    weights = key[:, INDEX_DIM:]
    if not _bundled(attn, rows):
        q_fp8, scaled = _indexer_q_quant_scale(
            query.view(rows, INDEX_HEADS, INDEX_DIM),
            weights,
            indexer.n_heads_padded,
            indexer.weights_scale,
            indexer.q_amax_floor,
        )
        indexer.indexer_op.forward_hip(x, q_fp8, None, scaled)
        return

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import _decode_logits_workspace

    decode = _index_metadata(ctx, attn).decode
    assert decode is not None  # _bundled checked the same metadata
    logits = _decode_logits_workspace(rows, indexer.max_model_len)
    index_logits(
        query,
        weights,
        indexer.k_cache.kv_cache,
        decode.seq_lens,
        decode.block_table,
        logits,
        indexer.weights_scale,
        indexer.q_amax_floor,
    )
    lens, topk = decode.seq_lens.reshape(-1), topk[:rows]
    if envs.VLLM_ROCM_ML5_INDEX_TOPK and rows <= TOPK_ROWS:
        from .gfx950_index_topk_fly import index_topk

        index_topk(logits, lens, topk)
    else:
        rocm_aiter_ops.indexer_top_k_decode(logits, 1, lens, topk, TOPK, stable=True)


direct_register_custom_op(
    op_name="ml5_attn_front",
    op_func=_front,
    mutates_args=["index_cache", "topk"],
    fake_impl=_front_fake,
)
direct_register_custom_op(
    op_name="ml5_attn_index",
    op_func=_index,
    mutates_args=["topk"],
    fake_impl=lambda x, query, key, topk, name: None,
)
