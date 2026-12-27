# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""When and in which workspace lane the gfx950 TP1 prefill experts start."""

from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm.models.mistral.mistral_large5.amd import (
    gfx950_tp1_gdp_expert_overlap as overlap,
)
from vllm.v1.worker import workspace


@pytest.fixture
def lanes(monkeypatch):
    """Lanes the experts ran in, with a two-lane manager and no GPU."""
    manager = workspace.WorkspaceManager(torch.device("cpu"), num_lanes=2)
    monkeypatch.setattr(overlap, "current_workspace_manager", lambda: manager)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    return []


def make_moe(lanes, early):
    def local_route(router_input, down_proj_input):
        lanes.append(workspace._workspace_lane.get())

    return NS(
        name="moe",
        latent_size=768,
        side=None,
        start=Mock(),
        done=Mock(),
        tp1_early_experts=early,
        local_route=local_route,
    )


def make_shortcut():
    shortcut = Mock(shape=(4096, 3072))
    shortcut.new_empty.return_value = Mock()
    return shortcut


def test_experts_wait_for_the_mixer(lanes):
    overlap.fork(make_moe(lanes, early=False), make_shortcut())
    assert lanes == []
    overlap.start("moe")
    assert lanes == [0]


def test_early_experts_start_at_the_fork_in_their_own_lane(lanes):
    overlap.fork(make_moe(lanes, early=True), make_shortcut())
    assert lanes == [1]
    assert workspace._workspace_lane.get() == 0
    overlap.start("moe")
    assert lanes == [1]
