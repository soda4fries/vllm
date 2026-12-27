# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Event order of the gfx1151 expert side stream. No GPU needed."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from vllm.models.mistral.mistral_large5.amd import moe as ml5_moe


class Event:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def record(self):
        self.log.append(f"record {self.name}")

    def wait(self):
        self.log.append(f"wait {self.name}")


@pytest.fixture
def layer(monkeypatch):
    log = []

    def local_route(router_input, down_proj_input):
        assert router_input is down_proj_input
        log.append("experts")
        return router_input[:, :2].clone()

    @contextmanager
    def stream(name):
        log.append(f"enter {name}")
        yield
        log.append("leave")

    fake = SimpleNamespace(
        overlap_max_rows=32,
        side="side",
        start=Event("start", log),
        done=Event("done", log),
        local_route=local_route,
        log=log,
    )
    context = SimpleNamespace(
        no_compile_layers={"moe": fake}, cudagraph_runtime_mode=None
    )
    monkeypatch.setattr(ml5_moe, "get_forward_context", lambda: context)
    monkeypatch.setattr(ml5_moe, "_resolve_layer_name", lambda name: name)
    monkeypatch.setattr(torch.cuda, "stream", stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: "main")
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *_: None)
    return fake


def run(rows):
    x = torch.arange(rows * 4.0).view(rows, 4)
    mark = ml5_moe._mark(x, "moe")
    local = ml5_moe._late_fork(x, mark, 2, "moe")
    ml5_moe._late_join_inplace(local, x, "moe")
    assert torch.equal(local, x[:, :2])


@pytest.mark.parametrize("rows", [1, 4, 32])
def test_experts_wait_for_the_mark_and_join_before_use(layer, rows):
    run(rows)
    assert layer.log == [
        "record start",
        "enter side",
        "wait start",
        "experts",
        "record done",
        "leave",
        "wait done",
    ]


def test_wider_batches_stay_on_the_main_stream(layer):
    run(33)
    assert layer.log == ["experts"]


def test_ordered_mark_passes_the_mixer_input_through(layer):
    x = torch.arange(16.0).view(4, 4)
    assert ml5_moe._mark(x, "moe", ordered=True) is x
    assert ml5_moe._mark_fake(x, "moe", ordered=True).shape == x.shape
    assert ml5_moe._mark(x, "moe").shape == ml5_moe._mark_fake(x, "moe").shape == (1,)
    assert layer.log == ["record start"] * 2


def test_draft_experts_start_before_the_attention(layer):
    def project_up(routed):
        layer.log.append("up")
        return routed.repeat(1, 2)

    layer.prefill_overlap, layer.draft_overlap = False, True
    layer.project_up = project_up
    x = torch.arange(4.0).view(1, 4)
    local = ml5_moe._fork(x, 4, "moe")
    layer.log.append("attention")
    ml5_moe._join_inplace(local, x, x, "moe")
    assert torch.equal(local, x[:, :2].repeat(1, 2))
    assert layer.log == [
        "record start",
        "enter side",
        "wait start",
        "experts",
        "up",
        "record done",
        "leave",
        "attention",
        "wait done",
    ]


@pytest.mark.parametrize("switch", ["MOE_OVERLAP", "EARLY_FORK", "DRAFT_OVERLAP"])
def test_switches_default_off(monkeypatch, switch):
    from vllm import envs

    name = f"VLLM_ROCM_ML5_GFX1151_{switch}"
    monkeypatch.delenv(name, raising=False)
    assert not getattr(envs, name)
