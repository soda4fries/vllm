# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode copies of gfx1151 dense weights whose values are 4 to 6 bit MX floats.

The owner weight stays in MXFP8 or BF16 and serves every other width. A copy
returns the bits of the kernel it replaces: the MXFP8 GEMV (M <= 7) or the BF16
wvSplitK order (M <= 5).
"""

import weakref
from dataclasses import dataclass

import torch


@dataclass
class DecodeCopy:
    codes: torch.Tensor  # uint8 [N, K * bits / 8], see rdna_mx4_dense.pack_mx
    scales: torch.Tensor  # uint8 E8M0 [N, K / 32]
    bits: int
    split_order: bool

    @property
    def max_rows(self) -> int:
        return 5 if self.split_order else 7

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        n, k = self.scales.shape[0], 32 * self.scales.shape[1]
        m = x.numel() // k
        x_arg = x.contiguous().view(-1)
        y = x.new_empty((*x.shape[:-1], n))
        words, scales = self.codes.view(-1).view(torch.int32), self.scales.view(-1)
        stream = torch.cuda.current_stream()
        if self.split_order:
            from .rdna_mx4_exact import _build_gemv_1151

            _build_gemv_1151(m, n, k, BITS=self.bits)(
                x_arg.view(torch.int32), words, scales, y.view(-1), stream
            )
        else:
            from ..mxfp8.rdna_mx4_dense import _build_gemv

            _build_gemv(m, n, k, False, False, BITS=self.bits)(
                x_arg.view(torch.int32), words, scales, x_arg, y.view(-1), stream
            )
        return y

    def gdp_pair(self, x: torch.Tensor, db: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """BF16 [M, K] through this copy and contiguous BF16 rows `db`, one launch."""
        from .rdna_mx4_exact import _build_gemv_1151_fused

        n, k = self.scales.shape[0], 32 * self.scales.shape[1]
        m, n2 = x.shape[0], db.shape[0]
        y, y2 = x.new_empty((m, n)), x.new_empty((m, n2))
        _build_gemv_1151_fused(m, n, n2, k, BITS=self.bits)(
            x.contiguous().view(-1).view(torch.int32),
            self.codes.view(-1).view(torch.int32),
            self.scales.view(-1),
            db.view(-1).view(torch.int32),
            y.view(-1),
            y2.view(-1),
            torch.cuda.current_stream(),
        )
        return y, y2


_COPIES: dict[int, tuple[weakref.ref, DecodeCopy]] = {}


def register(
    weight: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, bits: int = 4
) -> None:
    """Pack uint8 codes [N, K] (sign on top) next to their owner `weight`."""
    from ..mxfp8.rdna_mx4_dense import pack_mx

    copy = DecodeCopy(
        torch.cat([pack_mx(rows, bits) for rows in codes.split(1024)]),
        scales,
        bits,
        weight.dtype == torch.bfloat16,
    )
    ptr = weight.data_ptr()

    def drop(ref: weakref.ref) -> None:
        if ptr in _COPIES and _COPIES[ptr][0] is ref:
            del _COPIES[ptr]

    _COPIES[ptr] = weakref.ref(weight, drop), copy


def lookup(weight: torch.Tensor, m: int) -> DecodeCopy | None:
    if not _COPIES or (entry := _COPIES.get(weight.data_ptr())) is None:
        return None
    owner, copy = entry[0](), entry[1]
    if owner is None or owner.shape != weight.shape or owner.dtype != weight.dtype:
        return None
    return copy if 0 < m <= copy.max_rows else None
