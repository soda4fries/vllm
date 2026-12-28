# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx12 FlyDSL primitives for gfx1201 MXFP4 experts.

The rest (E2M1 decode tables, the route sort and the top-k sum) is shared with
gfx1151 through `flydsl_moe_gfx1151`.
"""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm

from vllm.models.mistral.mistral5.amd.flydsl_moe_gfx1151 import (
    _decode_mxfp4_word_fast,
    _decode_mxfp4_word_slow,
    _make_mxfp4_perm_tables,
)

# Largest byte offset a raw buffer descriptor addresses.
MAX_BUF_BYTES = (1 << 31) - 1
# gfx12 TH_LOAD_NT / TH_STORE_NT cache policy.
NT_AUX = 1


def _wmma_bf16(a, b, c):
    """gfx12 16x16x16 BF16 WMMA with eight BF16 per lane in `a` and `b`."""
    ty = ir.VectorType.get([8], ir.IntegerType.get_signless(16))
    out = ir.VectorType.get([8], fx.Float32.ir_type)
    left = llvm.bitcast(ty, a.ir_value())
    right = llvm.bitcast(ty, b.ir_value())
    return fx.Vector(
        fx.rocdl.wmma_f32_16x16x16_bf16_(out, left, right, c.ir_value()),
        shape=8,
        dtype=fx.Float32,
    )


def scale_f32(sb):
    # E8M0 exponent zero represents the FP32 subnormal 2**-127.
    return (sb == 0).select(fx.Int32(0x400000), sb << 23).bitcast(fx.Float32)


def decode_pair(w0, w1, sb, is_edge):
    """Decode two words of one 32-element group; edge scales multiply in FP32."""
    if is_edge:
        sf = scale_f32(sb)
        return (
            fx.Vector.from_elements(_decode_mxfp4_word_slow(w0, sf), fx.Int32),
            fx.Vector.from_elements(_decode_mxfp4_word_slow(w1, sf), fx.Int32),
        )
    tables = _make_mxfp4_perm_tables(sb)
    return (
        fx.Vector.from_elements(_decode_mxfp4_word_fast(w0, *tables), fx.Int32),
        fx.Vector.from_elements(_decode_mxfp4_word_fast(w1, *tables), fx.Int32),
    )
