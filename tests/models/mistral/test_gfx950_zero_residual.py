# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pickle
from types import SimpleNamespace as NS

import pytest
import torch
import triton
import triton.language as tl
from torch._inductor.runtime.hints import DeviceProperties, HeuristicType
from torch._inductor.runtime.triton_heuristics import cached_autotune

from vllm import _aiter_ops
from vllm.models.mistral.mistral_large5.amd import gfx950_zero_residual as zr

META = {"num_load": 0, "num_store": 1, "num_reduction": 0}
MI355X = DeviceProperties(
    type="hip",
    index=0,
    multi_processor_count=256,
    cc=0,
    max_threads_per_block=1024,
    warp_size=64,
)


@pytest.fixture
def capturing(monkeypatch: pytest.MonkeyPatch):
    state = [False]
    monkeypatch.setenv("VLLM_ROCM_ML5_ZERO_RESIDUAL", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state[0])
    monkeypatch.setattr(zr, "_pending", set())
    monkeypatch.setattr(
        zr.CachingAutotuner, "run", lambda self, out, *_, **__: out.fill_(0)
    )
    return state


def zero(out_ptr0, xnumel):
    tl.store(out_ptr0, tl.full([1], 0.0, tl.float32))


def one(out_ptr0, xnumel):
    tl.store(out_ptr0, tl.full([1], 1.0, tl.float32))


def negative_zero(out_ptr0, xnumel):
    tl.store(out_ptr0, tl.full([1], -0.0, tl.float32))


def fill_kernel(source=zero, restored: bool = False):
    """Build a kernel as Inductor's generated code does."""
    kernel = cached_autotune(
        [4096],
        [triton.Config({}, num_warps=1, num_stages=1)],
        {"signature": {"out_ptr0": "*bf16", "xnumel": "i32"}, "device": MI355X},
        HeuristicType.POINTWISE,
        inductor_meta=dict(META),
        caching_autotuner_cls=zr.FillKernel,
    )(triton.jit(source))
    if restored:
        # What a hit in Inductor's graph cache returns.
        kernel.prepare_for_pickle()
        kernel = pickle.loads(pickle.dumps(kernel))
        kernel.restore_after_unpickle(None)
        assert kernel.fn.fn is None
    return kernel


def buffer(rows: int = 4) -> torch.Tensor:
    return torch.full((rows, 768), 7, dtype=torch.bfloat16)


@pytest.mark.parametrize("restored", [False, True])
def test_only_positive_zero_fills_match(restored: bool):
    assert zr.FillKernel.matches(META)
    assert not zr.FillKernel.matches(META | {"num_load": 1})
    assert fill_kernel(zero, restored).stores_zero
    assert not fill_kernel(one, restored).stores_zero
    assert not fill_kernel(negative_zero, restored).stores_zero


@pytest.mark.parametrize("restored", [False, True])
@pytest.mark.parametrize("rows", [1, 4], ids=["no_drafts", "mtp3"])
def test_decode_graph_reads_the_shared_zeros(
    monkeypatch: pytest.MonkeyPatch, capturing: list[bool], rows: int, restored: bool
):
    read = []

    def fused_norm(x, residual, weight, eps, **_):
        read.append(residual)
        return x + residual, residual

    comm = NS(
        aiter_ca=NS(custom_fused_ar_rms=fused_norm),
        use_1stage_fused_ar_rms=lambda x: True,
    )
    monkeypatch.setattr(_aiter_ops.rocm_aiter_ops, "get_aiter_allreduce", lambda: comm)
    fills = [fill_kernel(restored=restored) for _ in range(28)]
    x, weight = torch.ones(rows, 768, dtype=torch.bfloat16), torch.ones(768)
    # Start-up runs each decode size eagerly, then captures it.
    for capturing[0] in (False, True):
        for kernel in fills:
            residual = buffer(rows)
            kernel.run(residual, residual.numel())
            assert bool(residual.any()) == capturing[0]
            out, _ = _aiter_ops._rocm_aiter_fused_allreduce_rmsnorm_impl(
                x, residual, weight, 1e-6
            )
            assert torch.equal(out, x)
    assert len({zeros.data_ptr() for zeros in read[28:]}) == 1
    assert not zr._pending


@pytest.mark.parametrize("stale", ["switch", "kernel"])
def test_cached_kernels_fall_back_to_the_fill(
    monkeypatch: pytest.MonkeyPatch, capturing: list[bool], stale: str
):
    kernel, out = fill_kernel(restored=True), buffer()
    if stale == "switch":
        monkeypatch.setenv("VLLM_ROCM_ML5_ZERO_RESIDUAL", "0")
    else:
        del kernel.stores_zero
    capturing[0] = True
    kernel.run(out, out.numel())
    assert not out.any() and not zr._pending


def test_skips_the_launch_only_while_capturing(capturing: list[bool]):
    kernel, eager = fill_kernel(), buffer()
    kernel.run(eager, eager.numel())
    assert not eager.any() and zr.shared(eager) is eager

    capturing[0] = True
    first, second, long = buffer(), buffer(), buffer(81)
    kernel.run(first, first.numel())
    zeros = zr.shared(first)
    kernel.run(second, second.numel())
    assert zeros.data_ptr() == zr.shared(second).data_ptr()
    assert first.all() and zeros.shape == first.shape and not zeros.any()
    kernel.run(long, long.numel())
    assert not long.any() and zr.shared(long) is long


def test_raises_if_the_norm_does_not_read_the_fill_next(capturing: list[bool]):
    kernel, out = fill_kernel(), buffer()
    zr.shared(buffer())
    capturing[0] = True
    kernel.run(out, out.numel())
    with pytest.raises(RuntimeError, match="no fused norm"):
        zr.shared(buffer())
    with pytest.raises(RuntimeError, match="no fused norm"):
        kernel.run(buffer(), out.numel())
