# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank-local NemoChonk MXFP8 startup probes for the pinned gfx950 AITER tables."""

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# One M per dispatch key, including ragged 4-wave tails and scale shuffles.
# Check against all 1..16384 with tools/check_mi_rc3b_tiles.py on image changes.
_COMMON = (1, 2, 17, 33, 65, 129, 257, 513, 1025, 2049)
_WITNESSES = {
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


def warmup_mx8_prefill(device: torch.device, tp: int, rank: int) -> None:
    from aiter import gemm_a8w8_blockscale_bpreshuffle

    # Call AITER directly so padding, graph replay and optional fast paths
    # cannot bypass a tuned tile. Zero weights are invariant under preshuffle.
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
        for m in _WITNESSES[n, k]:
            x, xs = operands(m, k)
            gemm_a8w8_blockscale_bpreshuffle(x, weight, xs, ws, dtype=torch.bfloat16)
            count += 1
    logger.info("ML5 MXFP8 prefill warmup TP=%d rank=%d calls=%d", tp, rank, count)
