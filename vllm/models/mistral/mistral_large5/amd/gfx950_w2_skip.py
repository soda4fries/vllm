# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ML5 routed expert W2 on gfx950 that does not read the rows ReLU squared zeroes.

The row layout, the idea to skip dead rows and the transposing reads come from
`moe/mxfp4_relu2_norm_h8192_i4096_e32_top8` of
https://github.com/Inferact/amd-kernels at 3b70bbe (Apache-2.0).

W1 with `PACK` packs the live intermediate columns of each block of 16 rows, 128
columns (one K step) at a time. Here the weights of one column are contiguous. A wave
loads its share of the packed columns into registers and passes it through LDS, where
transposing reads restore the operands of `compile_stage2_w2`. The scaled MFMAs and
their K order are the same. A dead column reads some live one's codes, which are
always finite, and multiplies exact zeros.

A load costs the same for one lane as for 64, and a wave issues an instruction every
four to five cycles. That is why the rows are packed first and the K loop is short.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.qkv_front_common import PRELOAD_HINTS
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.compiler.mlir_utils import convert_to_mlir_attr
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

H, INTER, WAVES = 768, 4096, 4
K_STEPS, K_SCB = INTER // 128, INTER // 256
SLICE, TILE = 256, 128  # output columns of a 128-byte weight row and of a workgroup
ROW_BYTES = SLICE // 2
RING = 4  # K steps of weights in LDS
AHEAD, DENSE_AHEAD = 10, 6  # K steps of weights in flight
A_AHEAD = 6  # K steps of activations in flight in dense blocks
ALU_MAY_CROSS = 0x406  # sched_barrier: keep the source order of loads and MFMAs
OUT_OF_RANGE = 0x40000000


@torch.inference_mode()
def w2_to_rows(w2: torch.Tensor) -> torch.Tensor:
    """Checkpoint W2 codes [E, H, I/2] as [E, H/SLICE, I, SLICE/2], same bytes.

    Byte j of a row holds output columns 2j and 2j+1 of the slice.
    """
    E, _, half = w2.shape
    out = torch.empty(
        (E, H // SLICE, 2 * half, SLICE // 2), dtype=torch.uint8, device=w2.device
    )
    for e in range(E):
        codes = torch.stack((w2[e] & 15, w2[e] >> 4), 2)
        codes = codes.view(H // SLICE, SLICE // 2, 2, 2 * half)
        out[e] = (codes[:, :, 0] | codes[:, :, 1] << 4).transpose(1, 2)
    return out


def _raw(x):
    return x.ir_value() if hasattr(x, "ir_value") else x


def _lds(address):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int32(address)))


def _transposed(address):
    """Lane l gets nibble l of the 8-byte rows its 16-lane group addresses."""
    return Vec(_rocdl_ops.ds_read_tr4_b64_(T.vec(2, T.i32), _lds(address)))


def _mfma(a, w, acc, sa, sw, byte):
    """`_mfma_fp8_fp4` as an intrinsic, so LLVM inserts the MFMA wait states."""
    acc = Vec.filled(4, 0.0, fx.Float32) if acc is None else acc
    fx.rocdl.sched_barrier(ALU_MAY_CROSS)
    out = fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(
        T.vec(4, T.f32),
        [_raw(a), _raw(w), _raw(acc), 0, 4, 0, _raw(sa), byte, _raw(sw)],
    )
    fx.rocdl.sched_barrier(ALU_MAY_CROSS)
    return out


def _load16(address):
    ty = T.vec(4, T.i32)
    return Vec(llvm.load(ty, _lds(address), alignment=16))


def _barrier():
    """`s_barrier` without the wait for all LDS reads that `gpu.barrier` implies."""
    for part in ("fence", "barrier", "fence"):
        if part == "fence":
            llvm.FenceOp(llvm.AtomicOrdering.seq_cst, syncscope="singlethread")
        else:
            llvm.call_intrinsic(None, "llvm.amdgcn.s.barrier", [], [], [])


@functools.cache
def compile_w2_skip():
    """Compute W2 from its live columns and apply route weights in FP32.

    Blocks with at most eight rows and 64 live columns in every step take one weight
    load per wave and step. Other blocks take two.
    """
    W2_EXPERT_BYTES, S2_EXPERT_BYTES = H * INTER // 2, H * INTER // 32
    TABLE_BYTES = 3 * INTER

    # LDS holds the weight row of every slot and step, groups of 4 KB of activations,
    # then the weight ring. Three workgroups fit a compute unit.
    ROWS_BYTES = 128 * K_STEPS
    SPARSE_GROUPS, DENSE_GROUPS = K_STEPS // 4, A_AHEAD // 2 + 1
    LDS_BYTES = ROWS_BYTES + 4096 * max(SPARSE_GROUPS + RING, DENSE_GROUPS + 2 * RING)

    @fx.struct
    class Lds:
        raw: fx.Array[fx.Uint8, LDS_BYTES, 16]

    @flyc.kernel(name="ml5_s2_skip", known_block_size=[64 * WAVES, 1, 1])
    def kernel(
        arg_total_blks: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_blk_routes: fx.Int64,
        arg_acts: fx.Int64,
        max_blks: fx.Int32,
        routes: fx.Int32,
        arg_actq: fx.Int64,
        arg_w2: fx.Int64,
        arg_s2: fx.Int64,
        arg_wts: fx.Int64,
        arg_down: fx.Int64,
    ):
        tid = fx.thread_idx.x
        lane = tid % 64
        l16, q16 = lane % 16, lane // 16
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(tid // 64)))
        base = fx.Int32(fx.ptrtoint(fx.SharedAllocator().allocate(Lds).peek().raw.ptr))

        # Workgroups go round robin over eight XCDs. The two tiles that share 128-byte
        # weight rows sit eight apart, so one L2 serves both.
        group = fx.block_idx.x
        line = group // 16 * 8 + group % 8
        half = group // 8 % 2
        blk, part = line // (H // SLICE), line % (H // SLICE)
        first_col = part * SLICE + half * TILE

        def rsrc(address, size):
            return buffer_ops.create_buffer_resource_from_addr(
                address, num_records_bytes=size
            )

        def scalar(r, i):
            return fx.Int32(
                buffer_ops.buffer_load(
                    r, i, vec_width=1, dtype=fx.Int32, is_scalar=True
                )
            )

        def words(r, dword, count):
            return [
                Vec(
                    buffer_ops.buffer_load(
                        r, dword + 4 * i, vec_width=4, dtype=fx.Int32
                    )
                )
                for i in range(count)
            ]

        total_blks = scalar(rsrc(arg_total_blks, 4), fx.Int32(0))
        e = scalar(rsrc(arg_blk_expert, max_blks * 4), blk)
        cnt = scalar(rsrc(arg_blk_count, max_blks * 4), blk)
        row_base = q16 * 4
        route = words(rsrc(arg_blk_routes, max_blks * 64), blk * 16 + row_base, 1)
        # A lane reads a scale byte per step. The tables follow the scales. For each
        # step they hold two u16 positions per lane, then an i8 weight row per slot.
        acts = rsrc(arg_acts, max_blks * (INTER // 2 + TABLE_BYTES))
        scales = words(acts, (blk * 16 + l16) * 32 + q16 * 8, 2)
        table = max_blks * (INTER // 2) + blk * TABLE_BYTES

        def dma(r, dst, offset, soffset):
            _rocdl_ops.raw_ptr_buffer_load_async_lds(
                r,
                _lds(base + dst + wave * 1024),
                fx.Int32(16).ir_value(),
                _raw(offset),
                fx.Int32(soffset).ir_value(),
                fx.Int32(0).ir_value(),
                aux=convert_to_mlir_attr(0),
            )
            fx.rocdl.asyncmark()

        # A wave moves the slot rows of eight steps.
        at = table + (wave * 8 + lane // 8) * 384 + 256 + lane % 8 * 16
        dma(acts, 0, at, 0)

        # Without this LLVM moves the loads above below the branch.
        header = [total_blks, e, cnt, *route, *scales]
        llvm.InlineAsmOp(
            None,
            [_raw(v) for v in header],
            "",
            "s,s,s" + ",v" * (len(header) - 3),
            has_side_effects=True,
        )
        route = [fx.Int32(route[0][i]) for i in range(4)]
        if blk < total_blks:
            actq = rsrc(arg_actq, max_blks * 16 * INTER)
            w2 = rsrc(
                arg_w2
                + fx.Int64(e) * fx.Int64(W2_EXPERT_BYTES)
                + fx.Int64(part * (INTER * ROW_BYTES) + half * (TILE // 2)),
                INTER * ROW_BYTES - TILE // 2,
            )
            s2 = rsrc(arg_s2 + fx.Int64(e) * fx.Int64(S2_EXPERT_BYTES), S2_EXPERT_BYTES)
            wts = rsrc(arg_wts, routes * 4)
            down = rsrc(arg_down, routes * H * 4)
            in_row = blk * 16
            fx.rocdl.wait_asyncmark(0)
            fx.gpu.barrier()

            def slot_row(address):
                """The weight row of a slot, or -1."""
                row = llvm.load(T.i8, _lds(base + address), alignment=1)
                return fx.Int32(arith.extsi(T.i32, _raw(row)))

            # Slot 64 is in use in a step with more than 64 live columns.
            dense = slot_row(lane % K_STEPS * 128 + 64)

            def run(ahead, loads):
                # A group of activations holds four steps of 8 rows or two of 16.
                sparse = loads == 1
                span, groups = (4, SPARSE_GROUPS) if sparse else (2, DENSE_GROUPS)
                a_ahead = K_STEPS if sparse else A_AHEAD
                # LDS accesses since the last barrier.
                recent = [0]

                def a_stage(k):
                    group = k // span % groups
                    return ROWS_BYTES + group * 4096 + k % span * (4096 // span)

                def w_stage(k):
                    return ROWS_BYTES + groups * 4096 + k % RING * (loads * 4096)

                # Activations: a wave moves eight rows of one K step.
                a_row = lane // 8 + (0 if sparse else wave % 2 * 8)
                a_step = wave if sparse else wave // 2
                a_src = (in_row + a_row) * INTER + a_step * 128
                a_src = a_src + ((lane % 8) ^ (a_row // 2)) * 16
                a_src = (a_row < cnt).select(a_src, fx.Int32(OUT_OF_RANGE))

                def load_activations(k):
                    dma(actq, a_stage(k), a_src, k * 128)

                # Weights: a wave loads 64 bytes of each of its 16 slots. Slots rotate
                # the four pieces, so the reads below meet no bank conflicts.
                piece = ((lane % 4) ^ q16) * 16
                s_at = ((first_col // 32 + wave) * K_SCB) * 64 + lane
                slot_at = wave * 16 + lane // 4
                rows_of, staged, positions, weight_scales = {}, {}, {}, {}

                def read_rows(k):
                    rows_of[k] = [
                        slot_row(slot_at + (k * 128 + j * 64)) for j in range(loads)
                    ]
                    recent[0] += loads

                def load_weights(k):
                    positions[k] = fx.Int32(
                        buffer_ops.buffer_load(
                            acts,
                            table // 4 + lane,
                            vec_width=1,
                            dtype=fx.Int32,
                            soffset_bytes=k * 384,
                        )
                    )
                    if const_expr(k % 2 == 0):
                        weight_scales[k // 2] = buffer_ops.buffer_load(
                            s2,
                            s_at,
                            vec_width=1,
                            dtype=fx.Int32,
                            soffset_bytes=k // 2 * 256,
                        )
                    # A free slot's -1 is out of range.
                    staged[k] = [
                        Vec(
                            buffer_ops.buffer_load(
                                w2,
                                ((row << 7) + piece).shrui(fx.Int32(2)),
                                vec_width=4,
                                dtype=fx.Int32,
                                soffset_bytes=k * 128 * ROW_BYTES,
                            )
                        )
                        for row in rows_of.pop(k)
                    ]

                def stage_weights(k):
                    for j, value in enumerate(staged.pop(k)):
                        at = base + tid * 16 + w_stage(k) + j * 4096
                        llvm.StoreOp(_raw(value), _lds(at), alignment=16)
                    recent[0] += loads

                def await_step(k, issued):
                    """All waves staged step k and have done the LDS accesses before the
                    last barrier. LLVM may reorder those after it, so only count them.
                    """
                    fx.rocdl.wait_asyncmark(issued - 1 - k // span)
                    assert recent[0] < 15  # the largest lgkmcnt means no wait
                    fx.rocdl.s_waitcnt(lgkmcnt=recent[0])
                    recent[0] = 0
                    _barrier()

                # `ds_read_b64_tr_b4`: lane group q reads K rows 32q to 32q+31.
                pick = wave * 0x00100010
                # Lanes without a row read another one's.
                a_row = l16 % (32 // span)
                a_at = [
                    base + a_row * 128 + ((q16 + d) ^ (a_row // 2)) * 16 for d in (0, 4)
                ]

                def operands(k):
                    # LLVM would hoist this to the load and wait for it there.
                    fx.rocdl.sched_barrier(0)
                    pair = positions.pop(k) ^ pick
                    at = [base + (pair & 0xFFFF), base + pair.shrui(fx.Int32(16))]
                    w = []
                    for ni in range_constexpr(2):
                        lo, hi = (_transposed(p + (w_stage(k) + 8 * ni)) for p in at)
                        w.append(
                            Vec.from_elements([lo[0], lo[1], hi[0], hi[1]], fx.Int32)
                        )
                    lo, hi = (_load16(d + a_stage(k)) for d in a_at)
                    a = Vec.from_elements(
                        [v[i] for v in (lo, hi) for i in range(4)], fx.Int32
                    )
                    recent[0] += 6
                    return a, w

                wt = [
                    fx.Float32(
                        buffer_ops.buffer_load(
                            wts,
                            route[ri],
                            vec_width=1,
                            dtype=fx.Float32,
                            mask=row_base + ri < cnt,
                        )
                    )
                    for ri in range(4)
                ]
                for k in range_constexpr(min(ahead + 2, K_STEPS)):
                    read_rows(k)
                for k in range_constexpr(max(ahead, a_ahead)):
                    if const_expr(k % span == 0 and k < a_ahead):
                        load_activations(k)
                    if const_expr(k < ahead):
                        load_weights(k)

                # Step k is staged three steps and read back two steps before its
                # MFMAs. That hides the LDS latency.
                ready, issued = {}, a_ahead // span
                stage_weights(0)
                stage_weights(1)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                recent[0] = 0
                await_step(0, issued)
                ready[0] = operands(0)
                stage_weights(2)
                await_step(1, issued)
                ready[1] = operands(1)
                accs = [None] * 2
                for k in range_constexpr(K_STEPS):
                    if const_expr(k + ahead < K_STEPS):
                        load_weights(k + ahead)
                    if const_expr(k + 3 < K_STEPS):
                        stage_weights(k + 3)
                    if const_expr(k + 2 < K_STEPS):
                        issued = min(K_STEPS, k + a_ahead + span - 1) // span
                        await_step(k + 2, issued)
                        ready[k + 2] = operands(k + 2)
                    if const_expr(k + ahead + 2 < K_STEPS):
                        read_rows(k + ahead + 2)
                    # No wave reads the group before step k any more.
                    if const_expr(k % span == 0 and k + a_ahead < K_STEPS):
                        load_activations(k + a_ahead)
                    a, w = ready.pop(k)
                    byte = fx.Int32(scales[k // 16][k // 4 % 4]).shrui(
                        fx.Int32(k % 4 * 8)
                    )
                    for ni in range_constexpr(2):
                        accs[ni] = _mfma(
                            a,
                            w[ni],
                            accs[ni],
                            byte & 0xFF,
                            weight_scales[k // 2],
                            k % 2 * 2 + ni,
                        )
                fx.rocdl.sched_barrier(0)

                for ri in range_constexpr(4):
                    if row_base + ri < cnt:
                        for ni in range_constexpr(2):
                            val = fx.Float32(Vec(accs[ni])[ri]) * wt[ri]
                            col = first_col + (wave * 2 + ni) * 16 + l16
                            buffer_ops.buffer_store(val, down, route[ri] * H + col)

            packed = (dense == fx.Int32(-1)) & (cnt <= 8)
            mask = fx.rocdl.ballot(T.i64, _raw(packed))
            if fx.Int64(mask) == fx.Int64(-1):
                run(AHEAD, 1)
            else:
                run(DENSE_AHEAD, 2)

    @flyc.jit
    def launch(
        arg_total_blks: fx.Int64,
        arg_blk_expert: fx.Int64,
        arg_blk_count: fx.Int64,
        arg_blk_routes: fx.Int64,
        arg_acts: fx.Int64,
        max_blks: fx.Int32,
        routes: fx.Int32,
        arg_actq: fx.Int64,
        arg_w2: fx.Int64,
        arg_s2: fx.Int64,
        arg_wts: fx.Int64,
        arg_down: fx.Int64,
        groups: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_total_blks,
            arg_blk_expert,
            arg_blk_count,
            arg_blk_routes,
            arg_acts,
            max_blks,
            routes,
            arg_actq,
            arg_w2,
            arg_s2,
            arg_wts,
            arg_down,
        ).launch(grid=(groups, 1, 1), block=(64 * WAVES, 1, 1), stream=stream)

    # The header pointers come first, so its loads need no kernel argument load.
    launch.compile_hints = {**PRELOAD_HINTS, "waves_per_eu": 3}
    return launch


def run(headers, tensors, max_blks, routes, stream):
    """Launch W2 for the blocks `compile_prep_quant_sort` made.

    `headers`: total_blks, blk_expert, blk_count, blk_routes and the scales with the
    pack tables. `tensors`: codes, W2 rows, W2 scales, route weights and the output.
    """
    lines = max_blks * (H // SLICE)
    compile_w2_skip()(
        *(t.data_ptr() for t in headers),
        max_blks,
        routes,
        *(t.data_ptr() for t in tensors),
        -(-lines // 8) * 16,
        stream,
    )
