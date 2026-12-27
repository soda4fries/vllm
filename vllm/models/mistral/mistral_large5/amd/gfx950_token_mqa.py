# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused sparse-MQA decode for the widest TP1 verify batches on gfx950.

One launch replaces the index remap, the split kernel and the split merge of the
released decode path. It moves the FP8 value scales into the weights, which is
exact while a weight is a normal BF16 number. Tiles with a smaller weight take
the released operands instead.
"""

import functools

import torch

from vllm import envs
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import num_compute_units


@functools.cache
def _zero_row() -> torch.Tensor:
    """Row read in place of invalid entries."""
    return torch.zeros(1024, dtype=torch.uint8, device="cuda")


def enabled(heads: int) -> bool:
    if envs.VLLM_ROCM_ML5_TOKEN_MQA == "off" or heads != 16:
        return False
    _zero_row()  # Allocate outside graph pools.
    return True


def supported(
    q: torch.Tensor,
    topk: torch.Tensor,
    requests: torch.Tensor,
    table: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    """The released reduction tree has two splits at these sizes."""
    return (
        q.shape[0] > 0
        and num_compute_units(q.device.index) // q.shape[0] in (2, 3)
        and all(t.stride(-1) == 1 for t in (q, topk, requests, table, out))
        and topk.shape[-1] == 2048
        and all(q.stride(d) % 8 == out.stride(d) % 8 == 0 for d in (0, 1))
        and all(t.data_ptr() % 16 == 0 for t in (q, topk, out))
    )


def run(
    q: torch.Tensor,
    rows: torch.Tensor,
    topk: torch.Tensor,
    requests: torch.Tensor,
    table: torch.Tensor,
    page_size: int,
    page_stride: int,
    scale: float,
    out: torch.Tensor,
) -> torch.Tensor:
    """Attend each query to its request-relative top-k rows of an FP8 or BF16 cache."""
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    from .gfx950_token_mqa_fly import LOG2E, build

    tokens = q.shape[0]
    ptrs = (q, rows, topk, requests, table, out, _zero_row())
    ints = (
        q.stride(0),
        q.stride(1),
        out.stride(0),
        out.stride(1),
        topk.stride(0),
        table.stride(0),
        table.shape[1],
        page_size,
        page_stride,
        tokens,
    )
    _run_compiled(
        build(rows.dtype == torch.uint8),
        *(fx.Int64(t.data_ptr()) for t in ptrs),
        fx.Int64(rows.shape[0]),
        *(fx.Int32(v) for v in ints),
        fx.Float32(scale * LOG2E),
        fx.Int32(cdiv(tokens, 16) * 32),
        fx.Stream(torch.cuda.current_stream(q.device)),
    )
    return out
