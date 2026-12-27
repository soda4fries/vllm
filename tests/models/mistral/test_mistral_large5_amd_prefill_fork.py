# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of the gfx950 TP1 expert fork point. Streams and events are fakes."""

import contextlib
from types import SimpleNamespace

import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.models.mistral.mistral_large5.amd import gfx950_tp1_prefill_fork as fork


@pytest.fixture
def log(monkeypatch):
    calls: list[str] = []
    context = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE)
    monkeypatch.setattr(fork, "_parked", None)
    monkeypatch.setattr(fork, "get_forward_context", lambda: context)
    monkeypatch.setattr(
        torch.cuda, "stream", lambda s: contextlib.nullcontext(calls.append("side"))
    )
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, s: None)
    calls_ctx = SimpleNamespace(calls=calls, context=context)
    return calls_ctx


def _moe(log, point):
    def event(name):
        return SimpleNamespace(
            record=lambda: log.calls.append(f"{name}.record"),
            wait=lambda: log.calls.append(f"{name}.wait"),
        )

    def route(x, _):
        log.calls.append("experts")
        return x[:, :2] + 1

    return SimpleNamespace(
        tp1_prefill_fork=point,
        latent_size=2,
        side=None,
        start=event("start"),
        done=event("done"),
        local_route=route,
    )


def _gdp(log):
    fork.mark("prep")
    log.calls.append("stage_a")
    fork.mark("scan")
    log.calls.append("stage_b")
    fork.launch()


SIDE = ["side", "start.wait", "experts", "done.record"]


@pytest.mark.parametrize(
    "point,want",
    [
        ("prep", ["start.record", "stage_a", "stage_b", *SIDE, "done.wait"]),
        ("scan", ["stage_a", "start.record", "stage_b", *SIDE, "done.wait"]),
    ],
)
def test_order(log, point, want):
    moe = _moe(log, point)
    x = torch.zeros(4096, 3)
    local = fork.park(moe, x)
    _gdp(log)
    fork.finish(moe, local)
    assert log.calls == want
    assert torch.equal(local, x[:, :2] + 1)


def test_join_starts_parked_experts(log):
    # A mixed or dummy batch never reaches the fused GDP scan.
    moe = _moe(log, "scan")
    local = fork.park(moe, torch.zeros(4096, 3))
    fork.finish(moe, local)
    assert log.calls == ["start.record", *SIDE, "done.wait"]
    assert fork._parked is None
    assert local.eq(1).all()


def test_scan_without_parked_experts(log):
    _gdp(log)
    assert log.calls == ["stage_a", "stage_b"]


def test_active_gate(log):
    moe = _moe(log, "scan")
    rows = (1, 4095, 4096, 8192, 16384, 16385)
    assert [fork.active(moe, r) for r in rows] == [
        False,
        False,
        True,
        True,
        True,
        False,
    ]
    log.context.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
    assert not fork.active(moe, 8192)
    log.context.cudagraph_runtime_mode = CUDAGraphMode.NONE
    moe.tp1_prefill_fork = None
    assert not fork.active(moe, 8192)
