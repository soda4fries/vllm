# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Leave the zero fills before AITER's fused all-reduce + RMSNorm out of CUDA graphs.

A norm without a residual adds a freshly filled buffer. Without that fill in the FX
graph, Inductor groups and names other kernels differently, and their pinned configs
round differently. So the compiled code keeps the fill. Only its launch is left out,
and the fused op reads one shared zero buffer.
"""

import torch
from torch._inductor.runtime.triton_heuristics import CachingAutotuner

from vllm import envs
from vllm.models.common.ops.fused_allreduce_rms_norm import _zero_residual

ROWS = 80  # The most that AITER's one-stage kernel takes.
_pending: set[int] = set()


def _check_nothing_pending() -> None:
    if _pending:
        raise RuntimeError("A zero fill was left out, but no fused norm read it next")


class FillKernel(CachingAutotuner):
    """A generated kernel that loads nothing and stores one constant."""

    # Kernels that Inductor restores from its cache have lost their source.
    stores_zero = False

    def __init__(self, fn, *args, **kwargs):
        super().__init__(fn, *args, **kwargs)
        constants = [c for c in fn.fn.__code__.co_consts if isinstance(c, float)]
        self.stores_zero = str(constants) == "[0.0]"

    @staticmethod
    def matches(meta: dict) -> bool:
        accesses = [meta.get(k) for k in ("num_load", "num_store", "num_reduction")]
        return accesses == [0, 1, 0]

    def run(self, out, *args, **kwargs):
        if not (
            envs.VLLM_ROCM_ML5_ZERO_RESIDUAL  # A cached kernel can outlive it.
            and self.stores_zero
            and torch.cuda.is_current_stream_capturing()
            and out.ndim == 2
            and out.shape[0] <= ROWS
            and out.dtype == torch.bfloat16
        ):
            return super().run(out, *args, **kwargs)
        _check_nothing_pending()
        _pending.add(out.data_ptr())


def shared(residual: torch.Tensor) -> torch.Tensor:
    """The shared zeros if the fill of `residual` was left out, else `residual`."""
    if residual.shape[0] > ROWS:
        return residual
    # Eager warm-up allocates the buffer before any graph capture.
    zeros = _zero_residual(residual, ROWS)
    if residual.data_ptr() not in _pending:
        _check_nothing_pending()
        return residual
    _pending.clear()
    return zeros
