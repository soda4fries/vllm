# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlyDSL BF16-KV sparse-MQA prefill kernel for gfx950.

Replaces `triton_sparse_mqa_fwd` when the call needs a single split (prefill
and large batches). KV rows are 512 BF16 values: 256 of K, then 256 of V.

Each workgroup has two waves sharing one 16 KB XOR-swizzled K/V LDS buffer
and a 2 KB logits exchange buffer. Per 32-key tile, wave 0 scores keys 0-15
and wave 1 keys 16-31; after the exchange, wave 0 accumulates value dims
0-127 and wave 1 dims 128-255. A tile needs two barriers.

The output matches `triton_sparse_mqa_fwd` bit for bit: the same MFMA and
accumulation order over head_dim, the same 32-key tiles and masks, the same
online-softmax arithmetic and reduction tree, the same P @ V key order, and
the same epilogue.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import arith
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from vllm.models.mistral.mistral5.amd.sparse_mqa_fp8_prefill_gfx950 import (
    _ballot64,
    _bpermute_i32,
    _ds_read_tr16_v4bf16,
    _exp2_hw,
    _fma_f32,
    _get_compiled,
    _gload_i32,
    _gload_v4i32,
    _gstore_f32,
    _gstore_v2i32,
    _ieee_div_f32,
    _lds_load_v4f32,
    _lds_ptr,
    _lds_store_v4f32,
    _lds_store_v4i32,
    _lds_wait_0,
    _log2_hw,
    _maxnum_f32,
    _mfma_16x16x32_bf16,
    _pack_p_bf16x8,
    _pk_bf16_hw,
    _select_v4i32,
    _triton_max_32,
    _triton_sum_32,
    _v4i32_to_bf16x8,
)
from vllm.models.mistral.mistral5.amd.sparse_mqa_triton import triton_sparse_mqa_fwd
from vllm.utils.platform_utils import num_compute_units

HEAD_SIZE = 256
_KV_ROW_ELEMS = 2 * HEAD_SIZE
_LOG2E = 1.4426950408889634
_LOGE2 = 0.6931471805599453
_NEG_INF_BITS = 0xFF800000 - (1 << 32)
_POS_INF_BITS = 0x7F800000

# 16 KB K/V buffer, then 2 waves x 64 lanes x 16 B of logits.
_DOTS_LDS_OFF = 16384
_TOTAL_LDS_BYTES = 16384 + 2048


def _lds_load_v4i32(addr_i32):
    return Vec(fx.ptr_load(_lds_ptr(addr_i32, T.i32, 16), result_type=T.vec(4, T.i32)))


def _sw_c8(r, c8):
    """Unified 16 KB bijective XOR swizzle: 0 conflicts for write, K-read, V-tr16."""
    return c8 ^ ((r & fx.Int32(3)) << fx.Int32(1)) ^ ((r >> fx.Int32(2)) & fx.Int32(1))


def _off_c8(lds_base, r, c8):
    return lds_base + (r << fx.Int32(9)) + (_sw_c8(r, c8) << fx.Int32(4))


def _off_v_tr16(lds_base, r, d_tile, c4):
    c8 = (d_tile << fx.Int32(1)) + (c4 >> fx.Int32(1))
    return (
        lds_base
        + (r << fx.Int32(9))
        + (_sw_c8(r, c8) << fx.Int32(4))
        + ((c4 & fx.Int32(1)) << fx.Int32(3))
    )


def _emit_coop_tile(
    *,
    src_rows_l,
    vmask32_col,
    col_valid,
    kv_ptr,
    kv_row_bytes,
    num_rows,
    q_reg,
    accs,
    max_r,
    tot_r,
    scale_log2,
    lds_base,
    k_rd_my,
    v_rd_my,
    neg_inf,
    zero_f,
    zero_v4i,
    zero_v4f,
    wave_id,
    lane,
    col,
    grp,
):
    """One 32-key tile. Each wave loads 16 K rows and 16 V rows."""
    c8_lane = lane & fx.Int32(31)
    half_lane = lane >> fx.Int32(5)
    c8_bytes64 = (c8_lane << fx.Int32(4)).to(fx.Int64)
    v_c8_bytes64 = fx.Int64(HEAD_SIZE * 2) + c8_bytes64
    w_row_off = wave_id << fx.Int32(4)

    def load_8_rows_to_lds(p_start, is_v: bool):
        off64 = v_c8_bytes64 if const_expr(is_v) else c8_bytes64
        vs = []
        vbs = []
        for j in range_constexpr(4):
            r_idx = w_row_off + fx.Int32(2 * (p_start + j)) + half_lane
            rid = _bpermute_i32(r_idx, src_rows_l)
            r64 = rid.to(fx.Int64)
            vb = (rid >= fx.Int32(0)) & (r64 < num_rows)
            ptr = kv_ptr + vb.select(r64, fx.Int64(0)) * kv_row_bytes
            vs.append(_gload_v4i32(ptr + off64))
            vbs.append(vb)
        fx.rocdl.sched_barrier(0)
        for j in range_constexpr(4):
            r_idx = w_row_off + fx.Int32(2 * (p_start + j)) + half_lane
            _lds_store_v4i32(
                _select_v4i32(vbs[j], vs[j], zero_v4i),
                _off_c8(lds_base, r_idx, c8_lane),
            )

    # Each wave stages its own 16 K rows in its own 8 KB half of LDS.
    load_8_rows_to_lds(0, False)
    load_8_rows_to_lds(4, False)
    fx.rocdl.sched_barrier(0)
    _lds_wait_0()

    # Load this wave's first 8 V rows while it scores its keys.
    v0_vs = []
    v0_vbs = []
    for j in range_constexpr(4):
        r_idx = w_row_off + fx.Int32(2 * j) + half_lane
        rid = _bpermute_i32(r_idx, src_rows_l)
        r64 = rid.to(fx.Int64)
        vb = (rid >= fx.Int32(0)) & (r64 < num_rows)
        ptr = kv_ptr + vb.select(r64, fx.Int64(0)) * kv_row_bytes
        v0_vs.append(_gload_v4i32(ptr + v_c8_bytes64))
        v0_vbs.append(vb)
    fx.rocdl.sched_barrier(0)

    # Wave 0 scores keys 0-15, wave 1 keys 16-31.
    my_dots = zero_v4f
    kf = _lds_load_v4i32(k_rd_my)
    for c in range_constexpr(8):
        cur_k = kf
        if const_expr(c + 1 < 8):
            kf = _lds_load_v4i32(k_rd_my ^ fx.Int32((c + 1) << 6))
        my_dots = _mfma_16x16x32_bf16(_v4i32_to_bf16x8(cur_k), q_reg[c], my_dots)
        fx.rocdl.sched_barrier(0)

    dots_base = lds_base + fx.Int32(_DOTS_LDS_OFF)
    _lds_store_v4f32(
        my_dots, dots_base + ((wave_id << fx.Int32(6)) + lane) * fx.Int32(16)
    )

    # This wave's K rows are consumed: replace them with its 16 V rows.
    for j in range_constexpr(4):
        r_idx = w_row_off + fx.Int32(2 * j) + half_lane
        _lds_store_v4i32(
            _select_v4i32(v0_vbs[j], v0_vs[j], zero_v4i),
            _off_c8(lds_base, r_idx, c8_lane),
        )
    load_8_rows_to_lds(4, True)

    # Publishes the logits of both waves and all 32 V rows.
    fx.barrier()

    dots0 = _lds_load_v4f32(dots_base + lane * fx.Int32(16))
    dots1 = _lds_load_v4f32(dots_base + (fx.Int32(64) + lane) * fx.Int32(16))

    # Online softmax as in Triton; both waves compute the same P and rescale.
    l0 = []
    l1 = []
    m0 = []
    m1 = []
    for i in range_constexpr(4):
        sh0 = grp * fx.Int32(4) + fx.Int32(i)
        sh1 = sh0 + fx.Int32(16)
        iv0 = (((vmask32_col >> sh0) & fx.Int32(1)) != fx.Int32(0)) & col_valid
        iv1 = (((vmask32_col >> sh1) & fx.Int32(1)) != fx.Int32(0)) & col_valid
        m0.append(iv0)
        m1.append(iv1)
        l0.append(iv0.select(fx.Float32(dots0[i]) * scale_log2, neg_inf))
        l1.append(iv1.select(fx.Float32(dots1[i]) * scale_log2, neg_inf))

    tile_max = _triton_max_32(l0, l1)
    cur_max = max_r[0]
    next_max = _maxnum_f32(cur_max, tile_max)
    safe_max = (next_max == neg_inf).select(zero_f, next_max)
    rescale = _exp2_hw(cur_max - safe_max)

    p0 = [m0[i].select(_exp2_hw(l0[i] - safe_max), zero_f) for i in range_constexpr(4)]
    p1 = [m1[i].select(_exp2_hw(l1[i] - safe_max), zero_f) for i in range_constexpr(4)]

    tile_sum = _triton_sum_32(p0, p1)
    new_tot = _fma_f32(tot_r[0], rescale, tile_sum)
    tot_r[0] = new_tot
    max_r[0] = next_max

    p_bf16 = _pack_p_bf16x8(p0, p1)

    # P @ V: wave 0 accumulates value dims 0-127, wave 1 dims 128-255.
    tr0 = _ds_read_tr16_v4bf16(v_rd_my)
    tr1 = _ds_read_tr16_v4bf16(v_rd_my + fx.Int32(8192))
    for dt in range_constexpr(8):
        cur_t0, cur_t1 = tr0, tr1
        if const_expr(dt + 1 < 8):
            rd_nxt = v_rd_my ^ fx.Int32((dt + 1) << 5)
            tr0 = _ds_read_tr16_v4bf16(rd_nxt)
            tr1 = _ds_read_tr16_v4bf16(rd_nxt + fx.Int32(8192))
        v_tr = _v4i32_to_bf16x8(
            Vec.from_elements([cur_t0[0], cur_t0[1], cur_t1[0], cur_t1[1]], fx.Int32)
        )
        old_acc = accs[dt].load()
        scaled_acc = Vec.from_elements(
            [fx.Float32(old_acc[i]) * rescale for i in range_constexpr(4)],
            fx.Float32,
        )
        accs[dt].store(_mfma_16x16x32_bf16(v_tr, p_bf16, scaled_acc))
        fx.rocdl.sched_barrier(0)

    # Both waves must finish reading V before the next tile overwrites it.
    fx.barrier()


@functools.cache
def _compile_bf16(*, HAS_COUNTS: bool):
    name = f"flydsl_smqa_bf16_c{int(HAS_COUNTS)}"

    @fx.struct
    class SmemSingle:
        raw: fx.Array[fx.Uint8, _TOTAL_LDS_BYTES, 16]

    @flyc.kernel(name=name, known_block_size=[128, 1, 1])
    def kernel(
        q_ptr: fx.Int64,
        kv_ptr: fx.Int64,
        idx_ptr: fx.Int64,
        cnt_ptr: fx.Int64,
        out_ptr: fx.Int64,
        max_ptr: fx.Int64,
        lse_ptr: fx.Int64,
        q_tok_stride: fx.Int64,
        q_head_stride: fx.Int64,
        kv_row_stride: fx.Int64,
        idx_tok_stride: fx.Int64,
        out_tok_stride: fx.Int64,
        out_head_stride: fx.Int64,
        num_rows: fx.Int64,
        num_tokens: fx.Int32,
        num_heads: fx.Int32,
        topk: fx.Int32,
        scale_log2: fx.Float32,
    ):
        lds_raw = fx.SharedAllocator().allocate(SmemSingle).peek().raw.ptr
        lds_base = fx.Int32(fx.ptrtoint(lds_raw))

        tid = fx.thread_idx.x
        wave_id = tid >> fx.Int32(6)
        lane = tid & fx.Int32(63)
        col = lane & fx.Int32(15)
        grp = lane >> fx.Int32(4)

        # Longest causal rows first.
        token = num_tokens - fx.Int32(1) - fx.block_idx.x

        if (token >= fx.Int32(0)) & (token < num_tokens):
            col_valid = col < num_heads
            safe_head = col_valid.select(col, fx.Int32(0))

            neg_inf = fx.Int32(_NEG_INF_BITS).bitcast(fx.Float32)
            pos_inf = fx.Int32(_POS_INF_BITS).bitcast(fx.Float32)
            zero_f = fx.Float32(0.0)
            one_f = fx.Float32(1.0)
            zero_v4i = Vec.filled(4, fx.Int32(0), fx.Int32)
            zero_v4f = Vec.filled(4, zero_f, fx.Float32)

            hi = topk
            if const_expr(HAS_COUNTS):
                cnt = _gload_i32(cnt_ptr + token.to(fx.Int64) * fx.Int64(4))
                hi = (cnt < topk).select(cnt, topk)
                hi = (hi > fx.Int32(0)).select(hi, fx.Int32(0))

            q_row_addr = (
                q_ptr
                + (
                    token.to(fx.Int64) * q_tok_stride
                    + safe_head.to(fx.Int64) * q_head_stride
                )
                * fx.Int64(2)
                + (grp * fx.Int32(16)).to(fx.Int64)
            )
            q_reg = [
                _v4i32_to_bf16x8(
                    _select_v4i32(
                        col_valid, _gload_v4i32(q_row_addr + fx.Int64(c * 64)), zero_v4i
                    )
                )
                for c in range_constexpr(8)
            ]

            accs = [fx.make_rmem_tensor(4, fx.Float32) for _ in range(8)]
            for dt in range_constexpr(8):
                accs[dt].fill(0)
            max_r = fx.make_rmem_tensor(1, fx.Float32)
            max_r[0] = neg_inf
            tot_r = fx.make_rmem_tensor(1, fx.Float32)
            tot_r[0] = zero_f

            idx_base = idx_ptr + token.to(fx.Int64) * idx_tok_stride * fx.Int64(4)
            kv_row_bytes = kv_row_stride * fx.Int64(2)

            k_rd_my = _off_c8(lds_base, col, grp) + (wave_id << fx.Int32(13))
            tr_r0 = (grp << fx.Int32(2)) + (col >> fx.Int32(2))
            v_rd_my = _off_v_tr16(
                lds_base, tr_r0, wave_id << fx.Int32(3), col & fx.Int32(3)
            )

            num_steps = (hi + fx.Int32(31)) >> fx.Int32(5)
            idx_k = lane & fx.Int32(31)

            nxt_idx_r = fx.make_rmem_tensor(1, fx.Int32)
            if num_steps > fx.Int32(0):
                in0 = idx_k < hi
                nxt_idx_r[0] = in0.select(
                    _gload_i32(idx_base + idx_k.to(fx.Int64) * fx.Int64(4)),
                    fx.Int32(-1),
                )

            for step_iv in range(num_steps):
                step = fx.Int32(step_iv)
                raw_l = nxt_idx_r[0]
                if (step + fx.Int32(1)) < num_steps:
                    nxt_offs = ((step + fx.Int32(1)) << fx.Int32(5)) + idx_k
                    in_n = nxt_offs < hi
                    nxt_idx_r[0] = in_n.select(
                        _gload_i32(idx_base + nxt_offs.to(fx.Int64) * fx.Int64(4)),
                        fx.Int32(-1),
                    )

                raw_val = (raw_l >= fx.Int32(0)) & (raw_l.to(fx.Int64) < num_rows)
                vm32 = fx.Int32(arith.trunci(T.i32, fx.as_ir_value(_ballot64(raw_val))))
                _emit_coop_tile(
                    src_rows_l=raw_l,
                    vmask32_col=vm32,
                    col_valid=col_valid,
                    kv_ptr=kv_ptr,
                    kv_row_bytes=kv_row_bytes,
                    num_rows=num_rows,
                    q_reg=q_reg,
                    accs=accs,
                    max_r=max_r,
                    tot_r=tot_r,
                    scale_log2=scale_log2,
                    lds_base=lds_base,
                    k_rd_my=k_rd_my,
                    v_rd_my=v_rd_my,
                    neg_inf=neg_inf,
                    zero_f=zero_f,
                    zero_v4i=zero_v4i,
                    zero_v4f=zero_v4f,
                    wave_id=wave_id,
                    lane=lane,
                    col=col,
                    grp=grp,
                )

            if col_valid:
                tot = tot_r[0]
                ml = max_r[0]
                nonempty = tot > zero_f
                denom = nonempty.select(tot, one_f)
                out_row_base = (
                    out_ptr
                    + (
                        token.to(fx.Int64) * out_tok_stride
                        + col.to(fx.Int64) * out_head_stride
                    )
                    * fx.Int64(2)
                    + ((wave_id << fx.Int32(8)) + (grp * fx.Int32(8))).to(fx.Int64)
                )
                for dt in range_constexpr(8):
                    av = accs[dt].load()
                    out2 = Vec.from_elements(
                        [
                            _pk_bf16_hw(
                                _ieee_div_f32(av[0], denom), _ieee_div_f32(av[1], denom)
                            ),
                            _pk_bf16_hw(
                                _ieee_div_f32(av[2], denom), _ieee_div_f32(av[3], denom)
                            ),
                        ],
                        fx.Int32,
                    )
                    _gstore_v2i32(out2, out_row_base + fx.Int64(dt * 32))
                if (wave_id == fx.Int32(0)) & (grp == fx.Int32(0)):
                    s_idx = token.to(fx.Int64) * num_heads.to(fx.Int64) + col.to(
                        fx.Int64
                    )
                    ln2 = fx.Float32(_LOGE2)
                    _gstore_f32(
                        nonempty.select((ml + _log2_hw(denom)) * ln2, pos_inf),
                        lse_ptr + s_idx * fx.Int64(4),
                    )
                    _gstore_f32(ml * ln2, max_ptr + s_idx * fx.Int64(4))

    @flyc.jit
    def launch(
        q_ptr: fx.Int64,
        kv_ptr: fx.Int64,
        idx_ptr: fx.Int64,
        cnt_ptr: fx.Int64,
        out_ptr: fx.Int64,
        max_ptr: fx.Int64,
        lse_ptr: fx.Int64,
        q_tok_stride: fx.Int64,
        q_head_stride: fx.Int64,
        kv_row_stride: fx.Int64,
        idx_tok_stride: fx.Int64,
        out_tok_stride: fx.Int64,
        out_head_stride: fx.Int64,
        num_rows: fx.Int64,
        num_tokens: fx.Int32,
        num_heads: fx.Int32,
        topk: fx.Int32,
        scale_log2: fx.Float32,
        gx: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            q_ptr,
            kv_ptr,
            idx_ptr,
            cnt_ptr,
            out_ptr,
            max_ptr,
            lse_ptr,
            q_tok_stride,
            q_head_stride,
            kv_row_stride,
            idx_tok_stride,
            out_tok_stride,
            out_head_stride,
            num_rows,
            num_tokens,
            num_heads,
            topk,
            scale_log2,
        ).launch(grid=(gx, 1, 1), block=(128, 1, 1), stream=stream)

    launch.compile_hints = {"waves_per_eu": 3}
    return launch


def can_use_gfx950_bf16_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    topk_length: torch.Tensor | None,
    out: torch.Tensor | None,
    num_splits: int | None,
    *,
    num_cus: int = 256,
) -> bool:
    """Whether the call is one the kernel reproduces: a single split."""
    if (
        q.ndim != 3
        or q.dtype != torch.bfloat16
        or q.shape[-1] != HEAD_SIZE
        or q.stride(-1) != 1
    ):
        return False
    tokens, heads, _ = q.shape
    if tokens == 0 or heads < 1 or heads > 16:
        return False
    if num_splits is not None:
        if num_splits != 1:
            return False
    else:
        if (num_cus // tokens) >= 2 and (indices.shape[-1] // 128) >= 2:
            return False
    if (
        kv.device != q.device
        or kv.dtype != torch.bfloat16
        or kv.ndim != 3
        or kv.shape[1:] != (1, _KV_ROW_ELEMS)
        or kv.stride(-1) != 1
        or kv.shape[0] <= 0
    ):
        return False
    if (
        q.data_ptr() % 16 != 0
        or (q.stride(0) * 2) % 16 != 0
        or (q.stride(1) * 2) % 16 != 0
        or kv.data_ptr() % 16 != 0
        or (kv.stride(0) * 2) % 16 != 0
    ):
        return False
    if (
        indices.ndim != 3
        or indices.shape[:2] != (tokens, 1)
        or indices.stride(-1) != 1
        or indices.dtype != torch.int32
        or indices.device != q.device
    ):
        return False
    if topk_length is not None and (
        topk_length.shape != (tokens,)
        or not topk_length.is_contiguous()
        or topk_length.dtype != torch.int32
        or topk_length.device != q.device
    ):
        return False
    return out is None or not (
        out.shape != q.shape
        or out.dtype != q.dtype
        or out.stride(-1) != 1
        or out.device != q.device
        or out.data_ptr() % 8 != 0
        or (out.stride(0) * 2) % 8 != 0
        or (out.stride(1) * 2) % 8 != 0
    )


def flydsl_sparse_mqa_bf16_prefill_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-split BF16-KV sparse-MQA prefill; see `can_use_gfx950_bf16_prefill`."""
    if attn_sink is not None:
        raise NotImplementedError("AMD sparse MQA does not support attention sinks")
    tokens, heads, _ = q.shape
    if out is None:
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    max_logits = torch.empty((tokens, heads), dtype=torch.float32, device=q.device)
    lse = torch.empty_like(max_logits)
    if tokens == 0:
        return out, max_logits, lse

    has_counts = topk_length is not None
    cnt_ptr = topk_length.data_ptr() if has_counts else indices.data_ptr()
    fn = _compile_bf16(HAS_COUNTS=has_counts)
    args = (
        int(q.data_ptr()),
        int(kv.data_ptr()),
        int(indices.data_ptr()),
        int(cnt_ptr),
        int(out.data_ptr()),
        int(max_logits.data_ptr()),
        int(lse.data_ptr()),
        int(q.stride(0)),
        int(q.stride(1)),
        int(kv.stride(0)),
        int(indices.stride(0)),
        int(out.stride(0)),
        int(out.stride(1)),
        int(kv.shape[0]),
        int(tokens),
        int(heads),
        int(indices.shape[-1]),
        float(sm_scale * _LOG2E),
        int(tokens),
        torch.cuda.current_stream(q.device),
    )
    _get_compiled(fn, *args)(*args)
    return out, max_logits, lse


def sparse_mqa_bf16_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use the FlyDSL kernel where it applies, else the Triton kernel."""
    if attn_sink is None and can_use_gfx950_bf16_prefill(
        q,
        kv,
        indices,
        topk_length,
        out,
        num_splits,
        num_cus=num_compute_units(q.device.index),
    ):
        return flydsl_sparse_mqa_bf16_prefill_fwd(
            q, kv, indices, sm_scale, None, topk_length, out, num_splits
        )
    return triton_sparse_mqa_fwd(
        q, kv, indices, sm_scale, attn_sink, topk_length, out, num_splits
    )
