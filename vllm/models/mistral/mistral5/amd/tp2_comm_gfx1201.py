# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5's gfx1201 TP2 collectives through `RdnaTP2AllReduce`, with the
TP communicator as fallback."""

import functools

import torch

from vllm.config import VllmConfig
from vllm.distributed import (
    get_tp_group,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
from vllm.distributed.device_communicators.rdna_tp2_all_reduce import (
    RdnaTP2AllReduce,
)
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.utils.torch_utils import direct_register_custom_op


@functools.cache
def install() -> RdnaTP2AllReduce | None:
    """Put `RdnaTP2AllReduce` into the TP communicator's empty quick-reduce
    slot. Collective: every rank calls it at init. The ranks exchange over
    PCIe when both GPUs report peer access, otherwise through host memory."""
    tp = get_tp_group()
    comm = tp.device_communicator
    if (
        tp.world_size != 2
        or not isinstance(comm, CudaCommunicator)
        or comm.qr_comm is not None
        or not all(in_the_same_node_as(tp.cpu_group, source_rank=0))
    ):
        return None
    ar = RdnaTP2AllReduce(tp.cpu_group, comm.device, push=True)
    if ar.disabled:
        return None
    comm.qr_comm = ar
    return ar


def all_gather(x: torch.Tensor, dim: int) -> torch.Tensor:
    ar = install()
    out = None if ar is None else ar.all_gather(x, dim)
    return tensor_model_parallel_all_gather(x, dim) if out is None else out


def _reduce_pair(x: torch.Tensor, rest: torch.Tensor) -> torch.Tensor:
    x, rest = x.flatten(), rest.flatten()
    ar = install()
    if ar is not None and ar.can_pair(x, rest):
        return ar.reduce_pair(x, rest)
    return tensor_model_parallel_all_reduce(torch.cat((x, rest)))


direct_register_custom_op(
    "mistral5_tp2_reduce_pair",
    _reduce_pair,
    fake_impl=lambda x, rest: x.new_empty(x.numel() + rest.numel()),
)


def reduce_pair(x: torch.Tensor, rest: torch.Tensor) -> torch.Tensor:
    """All-reduce of `x` and `rest` laid end to end, flattened."""
    return torch.ops.vllm.mistral5_tp2_reduce_pair(x, rest)


class TP2LogitsProcessor(LogitsProcessor):
    """Gathers the vocabulary shards through `all_gather`."""

    def _gather_logits(self, logits: torch.Tensor) -> torch.Tensor:
        if not self.use_all_gather:
            return super()._gather_logits(logits)
        return all_gather(logits, -1)


def logits_processor_cls(vllm_config: VllmConfig) -> type[LogitsProcessor]:
    """`TP2LogitsProcessor` on gfx1201 at TP2, else `LogitsProcessor`."""
    from vllm.platforms import current_platform

    if vllm_config.parallel_config.tensor_parallel_size != 2 or not (
        current_platform.is_rocm()
    ):
        return LogitsProcessor
    from vllm.platforms.rocm import on_gfx1201

    if not on_gfx1201():
        return LogitsProcessor
    install()
    return TP2LogitsProcessor
