# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serving steps that compile the kernels Mistral 5's MTP batches reach on gfx950.

The generic warmup runs one mixed prefill + decode step. Serving with MTP
also reaches kernels that specialize on the number of verifying requests,
on the prompt lengths of an 8K prefill and on the tuned tiles of the MXFP8
GEMMs. Compiling them during the first requests would stall those requests.
"""

import time
from typing import TYPE_CHECKING

import torch

from vllm import SamplingParams
from vllm.logger import init_logger
from vllm.models.mistral.mistral5.amd import mtp_serving_mode
from vllm.models.mistral.mistral5.amd.indexer import (
    Mistral5Indexer,
    MistralIndexerCache,
)
from vllm.models.mistral.mistral5.amd.sparse_mqa import MistralSparseMQAAttention
from vllm.models.mistral.mistral5.amd.sparse_mqa_triton import triton_sparse_mqa_fwd
from vllm.models.mistral.mistral5.quant_config import Mistral5QuantConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.mla.indexer import _BUILD_PREFILL_CHUNK_METADATA_KERNEL
from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view
from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
    FP8_DTYPE,
    rocm_fp8_paged_mqa_logits_triton,
)
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.worker.gpu.warmup import (
    _cap_num_warmup_reqs,
    _fixed_draft_counts,
    _num_draft_slots,
    _pack_prefill_lens,
    _run_step,
    _warmup_block_counter,
    _warmup_token_ids,
    _WarmupBlockIds,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

# One M per AITER MXFP8 dispatch key, including ragged 4-wave tails and scale
# shuffles, for the tuned tables the gfx950 image ships.
_COMMON = (1, 2, 17, 33, 65, 129, 257, 513, 1025, 2049)
_MXFP8_ROWS = {
    (4608, 3072): _COMMON + (5, 4112, 4577, 4592, 16257),
    (512, 3072): _COMMON + (3, 4097, 8193),
    (3072, 4096): _COMMON + (3, 4112, 4577, 4592, 5377, 6657, 10753, 12289),
    (4096, 3072): _COMMON + (5, 4097, 8208, 8673, 8688, 9217),
    (12288, 3072): _COMMON + (3, 4112, 4577, 4592, 16257),
    (3072, 12288): _COMMON + (3, 5, 4112, 4577, 4592, 5377, 6657, 10753, 12289),
    (3072, 6144): _COMMON + (9, 4097, 8193, 12161),
    (2560, 3072): _COMMON + (3, 4112, 4577, 4592, 6401, 8193, 13057),
    (3072, 2048): _COMMON + (3, 4112, 4577, 4592, 5377, 6657, 10753, 12289),
    (2048, 3072): _COMMON + (3, 9, 4097, 8208, 8673, 8688, 10241),
    (6144, 3072): _COMMON + (5, 9, 24, 49, 353, 631, 1473, 2497, 4097, 12161, 16257),
    (3072, 3072): _COMMON + (5, 4112, 4577, 4592, 5377, 6657, 10753, 12289),
}
# TP2 prompt lengths that reach the long top-k and Triton alignment variants.
_TP2_PROMPTS = (3060, 6400, 6660, 8191, 8192, 10760, 12288, 12296, 16264)
# TP2 later steps of a prompt, (context, query): the short top-k, then the
# scorer's two tiles past the token budget.
_TP2_LATER_STEPS = ((2048, 8), (16128, 257), (16128, 2048))


def tp1_batches(max_num_reqs: int, spec_tokens: int) -> list[tuple[int, int, int]]:
    """(decode requests, prefill tokens, decode context) of the TP1 steps."""
    # The paged indexer specializes on the unpadded verification row count.
    # Eight-token seed prompts cover sparse MQA's 16/32/64/128-row splits.
    contexts = {1: 8192, 3: 2049, 5: 2040}
    batches = [
        (n, (512, 1024, 2048, 8192)[(n - 1) // 4] + n % 2, contexts.get(n, 8))
        for n in range(1, min(17, max_num_reqs))
    ]
    if spec_tokens == 1:
        # Cover both 128x128 and 128x256 MXFP8 remainder tiles.
        prefills = {17: 12288, 18: 11264}
        batches.extend(
            (n, prefills.get(n, 1024 + n % 2), 8)
            for n in range(17, min(65, max_num_reqs))
        )
    return batches


def tp2_batches() -> list[tuple[int, int, int]]:
    """(decode requests, prefill tokens, decode context) of the TP2 steps."""
    # Both route-count alignments on either side of the 1024-row expert tile
    # switch. Each MTP3 verification adds four rows.
    batches = [(4, 512, 8), (1, 513, 8), (1, 1024, 8), (4, 1024, 8), (1, 1025, 8)]
    # Full-model prompts, alone.
    return batches + [(0, length, 0) for length in _TP2_PROMPTS]


def _warmup_mxfp8_gemms(device: torch.device, tp: int) -> int:
    from aiter import gemm_a8w8_blockscale_bpreshuffle

    # Call AITER directly so padding, graph replay and other fast paths cannot
    # bypass a tuned tile. Zero weights are invariant under the preshuffle.
    def operands(rows: int, k: int):
        data = torch.zeros((rows, k), device=device, dtype=torch.uint8)
        scale = torch.full((rows, k // 32), 127, device=device, dtype=torch.uint8)
        return data.view(torch.float8_e4m3fn), scale.view(torch.float8_e8m0fnu)

    hidden = 3072
    attn, dense = 4096 // tp, 12288 // tp
    count = 0
    for n, k in (
        (attn + 512, hidden),  # fused QKV
        (512, hidden),  # replicated index Q
        (hidden, attn),  # O and shared W2
        (attn, hidden),  # shared W1
        (dense, hidden),
        (hidden, dense),
        (hidden, 2 * hidden // tp),  # MTP input
    ):
        weight, ws = operands(n, k)
        for m in _MXFP8_ROWS[n, k]:
            x, xs = operands(m, k)
            gemm_a8w8_blockscale_bpreshuffle(x, weight, xs, ws, dtype=torch.bfloat16)
            count += 1
    return count


def _warmup_bf16_sparse_mqa(model: torch.nn.Module) -> None:
    """Compile the BF16 sparse MQA splits for both alignments of the cache rows."""
    for layer in model.modules():
        if not isinstance(layer, MistralSparseMQAAttention) or layer.indexer is None:
            continue
        cache = layer.attn.kv_cache
        if cache.dtype != torch.bfloat16:
            continue
        rows, _ = flat_kv_row_view(cache[:, 0], cache.shape[2])
        q = cache.new_zeros((1, layer.num_heads, layer.head_dim))
        indices = layer.indexer.topk_indices_buffer[:1].unsqueeze(1)
        counts = indices.new_zeros((1,))
        # Cache extension can change the flattened row count's alignment.
        # Zero valid indices warm both views without reading KV.
        aligned = rows.shape[0] // 16 * 16
        for size in (aligned, aligned - 1):
            for splits in (1, 2, 4, 8, 16):
                triton_sparse_mqa_fwd(
                    q,
                    rows[:size].unsqueeze(1),
                    indices,
                    layer.scaling,
                    topk_length=counts,
                    num_splits=splits,
                )
        return


def _warmup_short_prompt_index(model_runner: "GPUModelRunner") -> None:
    """Compile the index kernels that only prompts of a few tokens reach.

    The paged scorer specializes on 1024 // rows. Running requests alone add
    whole MTP windows, but a prompt no longer than a window joins them with its
    own length. The prefill chunk metadata has a variant for one query token.
    """
    indexer = next(
        (
            m
            for m in model_runner.get_model().modules()
            if isinstance(m, Mistral5Indexer) and m.is_fp8
        ),
        None,
    )
    layers = model_runner.compilation_config.static_forward_context
    builder = next(
        (
            group.get_metadata_builder(0)
            for groups in model_runner.attn_groups
            for group in groups
            if isinstance(layers.get(group.layer_names[0]), MistralIndexerCache)
        ),
        None,
    )
    if indexer is None or builder is None:
        return
    chunk_keys = _BUILD_PREFILL_CHUNK_METADATA_KERNEL.get_warmup_keys(
        model_runner.vllm_config
    )
    _BUILD_PREFILL_CHUNK_METADATA_KERNEL.compile_many(
        [key for key in chunk_keys if key.query_slice_stop == 1]
    )
    tables = builder.expanded_block_table_buffer
    cache = indexer.k_cache.kv_cache.unsqueeze(-2)
    limit = min(tables.shape[0], 1024)
    for rows in sorted({1024 // rows: rows for rows in range(1, limit + 1)}.values()):
        # Empty contexts: the scorer launches without reading or writing.
        rocm_fp8_paged_mqa_logits_triton(
            torch.zeros(
                (rows, 1, indexer.n_heads_padded, indexer.head_dim),
                dtype=FP8_DTYPE,
                device=cache.device,
            ),
            cache,
            torch.zeros((rows, indexer.n_heads_padded), device=cache.device),
            builder.decode_seq_lens_buffer[:rows].zero_(),
            tables[:rows],
            indexer.max_model_len,
        )


# As the generic mixed and context prefill warmup steps sample.
_MIXED_PARAMS = SamplingParams(max_tokens=2, temperature=0.0, watermarking=False)
_CONTEXT_PARAMS = SamplingParams(max_tokens=1, temperature=0.0)


def _new_reqs(
    runner: "GPUModelRunner",
    blocks: _WarmupBlockIds,
    req_ids: list[str],
    num_tokens: int,
    block_counts: list[int],
    params: SamplingParams = _MIXED_PARAMS,
    num_computed_tokens: int = 0,
) -> list[NewRequestData]:
    token_ids = _warmup_token_ids(runner, num_tokens)
    return [
        NewRequestData(
            req_id=req_id,
            prompt_token_ids=token_ids,
            mm_features=[],
            sampling_params=params,
            pooling_params=None,
            packed_block_ids=blocks.alloc(block_counts),
            num_computed_tokens=num_computed_tokens,
            lora_request=None,
            prefill_token_ids=token_ids,
        )
        for req_id in req_ids
    ]


def _mixed_step(
    worker: "Worker", name: str, num_decodes: int, prefill: int, context: int
) -> bool:
    """Prefill `prefill` tokens beside `num_decodes` requests that verify a full
    set of drafts after a `context`-token prompt; the prefill alone if none."""
    runner = worker.model_runner
    depth = runner.vllm_config.num_scheduled_spec_tokens
    query_len = runner.decode_query_len
    max_prefill_len = runner.max_model_len - 1
    draft_slots = _num_draft_slots(runner)
    if num_decodes >= runner.max_num_reqs or (
        num_decodes
        and (
            context + query_len > max_prefill_len
            or num_decodes * (context + draft_slots) > runner.max_num_tokens
        )
    ):
        return False
    decode_tokens = num_decodes * query_len
    num_prefills = min(
        cdiv(prefill, max_prefill_len), runner.max_num_reqs - num_decodes
    )
    num_tokens = min(
        prefill + decode_tokens,
        decode_tokens + num_prefills * max_prefill_len,
        runner.max_num_tokens - (num_decodes + num_prefills) * draft_slots,
    )
    if num_tokens < 3 or num_tokens <= decode_tokens:
        return False
    prefill_tokens = num_tokens - decode_tokens
    prefill_lens = _pack_prefill_lens(
        prefill_tokens, cdiv(prefill_tokens, max_prefill_len), max_prefill_len
    )

    groups = runner.kv_cache_config.kv_cache_groups
    block_count = _warmup_block_counter(runner)
    seed_counts = [block_count(context, g) for g in groups]
    decode_counts = [block_count(context + query_len, g) for g in groups]
    deltas = [d - s for d, s in zip(decode_counts, seed_counts)]
    prefill_counts = [[block_count(n, g) for g in groups] for n in prefill_lens]
    blocks = _WarmupBlockIds(runner)

    def required() -> list[int]:
        return [
            d * num_decodes + sum(p) for d, *p in zip(decode_counts, *prefill_counts)
        ]

    # Drop extra prompts the KV cache cannot hold.
    while blocks.num_reqs_fitting(required()) < 1 and len(prefill_lens) > 1:
        prefill_lens.pop()
        prefill_counts.pop()
    if blocks.num_reqs_fitting(required()) < 1:
        return False
    blocks.ensure(1, required())

    decode_ids = [f"{name}_decode_{i}_" for i in range(num_decodes)]
    seed = SchedulerOutput.make_empty()
    seed.num_spec_tokens_to_schedule = depth
    seed.scheduled_new_reqs = _new_reqs(
        runner, blocks, decode_ids, context, seed_counts
    )
    seed.num_scheduled_tokens = dict.fromkeys(decode_ids, context)
    seed.total_num_scheduled_tokens = context * num_decodes

    mixed = SchedulerOutput.make_empty()
    mixed.num_spec_tokens_to_schedule = depth
    if decode_ids:
        cached = CachedRequestData.make_empty()
        cached.req_ids = decode_ids
        cached.num_computed_tokens = [context] * num_decodes
        cached.num_output_tokens = [1] * num_decodes
        cached.new_block_ids = [
            tuple(map(list, blocks.alloc(deltas))) if any(deltas) else None
            for _ in decode_ids
        ]
        mixed.scheduled_cached_reqs = cached
    mixed.num_scheduled_tokens = dict.fromkeys(decode_ids, query_len)
    mixed.scheduled_spec_decode_tokens = {r: [0] * depth for r in decode_ids}
    for i, (length, counts) in enumerate(zip(prefill_lens, prefill_counts)):
        req_id = f"{name}_prefill_{i}_"
        mixed.scheduled_new_reqs += _new_reqs(runner, blocks, [req_id], length, counts)
        mixed.num_scheduled_tokens[req_id] = length
    mixed.total_num_scheduled_tokens = decode_tokens + sum(prefill_lens)

    cleanup = SchedulerOutput.make_empty()
    cleanup.finished_req_ids = set(mixed.num_scheduled_tokens)
    if decode_ids:
        _run_step(worker.execute_model, worker.sample_tokens, seed)
    _run_step(worker.execute_model, worker.sample_tokens, mixed)
    _run_step(worker.execute_model, None, cleanup)
    return True


def _context_step(worker: "Worker", context: int, query_len: int) -> bool:
    """Prefill `query_len` tokens of prompts that hit about `context` tokens of
    cached context, as the later steps of a long prompt do."""
    runner = worker.model_runner
    context_len = min(runner.max_model_len - query_len - 1, context)
    if context_len <= 0:
        return False
    groups = runner.kv_cache_config.kv_cache_groups
    block_count = _warmup_block_counter(runner)
    counts = [block_count(context_len + query_len, g) for g in groups]
    blocks = _WarmupBlockIds(runner)
    num_reqs = min(
        cdiv(context, context_len),
        _cap_num_warmup_reqs(runner, runner.max_num_reqs, query_len),
        blocks.num_reqs_fitting(counts),
    )
    if num_reqs < 1:
        return False
    blocks.ensure(num_reqs, counts)
    req_ids = [f"_ml5_gfx950_context_{i}_" for i in range(num_reqs)]
    step = SchedulerOutput.make_empty()
    step.num_spec_tokens_to_schedule = runner.vllm_config.num_scheduled_spec_tokens
    step.scheduled_new_reqs = _new_reqs(
        runner,
        blocks,
        req_ids,
        context_len + query_len,
        counts,
        _CONTEXT_PARAMS,
        context_len,
    )
    step.num_scheduled_tokens = dict.fromkeys(req_ids, query_len)
    step.total_num_scheduled_tokens = num_reqs * query_len
    cleanup = SchedulerOutput.make_empty()
    cleanup.finished_req_ids = set(req_ids)
    _run_step(worker.execute_model, worker.sample_tokens, step)
    _run_step(worker.execute_model, None, cleanup)
    return True


def mistral5_gfx950_warmup(worker: "Worker") -> None:
    """Run the MTP serving shapes of Mistral 5 on gfx950."""
    from vllm.platforms.rocm import on_gfx950

    runner = worker.model_runner
    config = runner.vllm_config
    which = mtp_serving_mode(config)
    layers = config.compilation_config.static_forward_context.values()
    if (
        which is None
        or not on_gfx950()
        or runner.is_pooling_model
        or not any(isinstance(layer, MistralIndexerCache) for layer in layers)
    ):
        return
    start = time.perf_counter()
    if which == "tp1":
        batches = tp1_batches(runner.max_num_reqs, config.num_scheduled_spec_tokens)
        later_steps: tuple[tuple[int, int], ...] = ()
    else:
        batches, later_steps = tp2_batches(), _TP2_LATER_STEPS
        _warmup_bf16_sparse_mqa(runner.get_model())
    _warmup_short_prompt_index(runner)
    quant_config = config.quant_config
    if isinstance(quant_config, Mistral5QuantConfig) and quant_config.mxfp8_linears:
        _warmup_mxfp8_gemms(runner.device, config.parallel_config.tensor_parallel_size)

    warmed = 0
    runner.kv_connector.set_disabled(True)
    try:
        with _fixed_draft_counts(runner):
            for context, length in later_steps:
                warmed += _context_step(worker, context, length)
            for i, (n, prefill, context) in enumerate(batches):
                warmed += _mixed_step(worker, f"_ml5_gfx950_{i}", n, prefill, context)
    finally:
        runner.kv_connector.set_disabled(False)
    if runner.speculator is not None:
        runner.speculator.reset_state()
    logger.info(
        "Warmed %d mixed MTP batches in %.2f s", warmed, time.perf_counter() - start
    )
