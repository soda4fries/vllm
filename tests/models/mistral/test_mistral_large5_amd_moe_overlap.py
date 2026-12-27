# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Event order of the gfx1201 expert side stream. No GPU needed."""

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
    monkeypatch.setattr(torch.cuda, "stream", stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: "main")
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *_: None)
    return fake


def test_inductor_checks_shortcut_before_mark(layer):
    from vllm.models.mistral.mistral_large5.amd.gfx1201_overlap import ShortcutOrder

    def residual(x, late):
        normed = x + 1
        shortcut = x - 1
        mark = torch.ops.vllm.ml5_mark(normed, ml5_moe._encode_layer_name("moe"))
        if late:
            shortcut = shortcut + mark
        return normed, shortcut, mark

    compile_residual = torch.compile(
        residual, fullgraph=True, options={"_post_fusion_custom_pass": ShortcutOrder()}
    )
    x = torch.arange(16.0).view(4, 4)
    _, shortcut, mark = compile_residual(x, False)
    assert mark.marked_shortcut_ptr == shortcut.data_ptr()
    assert layer.log == ["record start"]
    with pytest.raises(torch._inductor.exc.InductorError, match="ML5 shortcut"):
        compile_residual(x, True)
    assert layer.log == ["record start"]


def test_unverified_mark_cannot_start_experts(layer):
    x = torch.arange(16.0).view(4, 4)
    mark = ml5_moe._mark(x, "moe")
    with pytest.raises(RuntimeError, match="verified shortcut producer"):
        ml5_moe._late_fork(x, mark, 2, "moe")
    assert layer.log == ["record start"]


def run(rows):
    x = torch.arange(rows * 4.0).view(rows, 4)
    mark = ml5_moe._mark(x + 1, "moe")
    mark.marked_shortcut_ptr = x.data_ptr()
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


@pytest.mark.parametrize("offset", [0, 1])
def test_copied_shortcut_moves_the_same_start_event_after_the_copy(layer, offset):
    x = torch.arange(17.0)[offset : offset + 16].view(4, 4)
    mark = ml5_moe._mark(x + 1, "moe")
    mark.marked_shortcut_ptr = x.data_ptr()
    # Simulate copy_if_misaligned on entry to a later graph piece. Also
    # cover copies of aligned tensors so the test rejects an alignment check.
    aligned = x.clone()
    layer.log.append("copy")
    local = ml5_moe._late_fork(aligned, mark, 2, "moe")
    ml5_moe._late_join_inplace(local, x, "moe")
    assert torch.equal(local, x[:, :2])
    assert layer.log == [
        "record start",
        "copy",
        "record start",
        "enter side",
        "wait start",
        "experts",
        "record done",
        "leave",
        "wait done",
    ]


@pytest.mark.parametrize("limit", [32, 48])
def test_wider_batches_stay_on_the_main_stream(layer, limit):
    layer.overlap_max_rows = limit
    run(limit + 1)
    assert layer.log == ["experts"]


@pytest.mark.parametrize("rows", [33, 36, 47, 48])
def test_the_48_row_limit_forks_and_joins_like_narrow_batches(layer, rows):
    layer.overlap_max_rows = 48
    run(rows)
    wide = layer.log.copy()
    layer.log.clear()
    run(4)
    assert wide == layer.log and len(wide) == 7


@pytest.mark.parametrize(
    ("rows", "enabled", "forks"),
    [(1, True, True), (48, True, True), (49, True, False), (4, False, False)],
)
def test_draft_fork_follows_the_target_order(layer, rows, enabled, forks):
    layer.overlap_max_rows, layer.draft_overlap = 48, enabled
    x = torch.arange(rows * 4.0).view(rows, 4)
    local = ml5_moe.MistralLatentMoE.draft_fork(layer, x)
    if not forks:
        assert local is None and layer.log == []
        return
    assert torch.equal(local, x[:, :2])
    order = ["record start", "enter side", "wait start", "experts", "record done"]
    assert layer.log == [*order, "leave"]


@pytest.mark.parametrize(
    "name",
    [
        "VLLM_ROCM_ML5_GFX1201_MOE_OVERLAP",
        "VLLM_ROCM_ML5_GFX1201_MOE_OVERLAP_48",
        "VLLM_ROCM_ML5_GFX1201_DRAFT_OVERLAP",
    ],
)
def test_switches_default_off(monkeypatch, name):
    from vllm import envs

    monkeypatch.delenv(name, raising=False)
    assert getattr(envs, name) is False
    monkeypatch.setenv(name, "1")
    assert getattr(envs, name) is True


@pytest.mark.parametrize("sizes", [(0, 0), (4, 0), (0, 4)])
@pytest.mark.parametrize("stream", ["main", "side"])
def test_side_stream_experts_reject_shared_scratch(monkeypatch, sizes, stream):
    from vllm.models.mistral.mistral_large5.amd import mxfp4_routed_experts as mx

    ran = []
    monkeypatch.setattr(mx, "aux_stream", lambda: "side")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    experts = SimpleNamespace(
        moe_config=SimpleNamespace(activation_clamped_relu2_limit=16.0),
        w1_scale=torch.ones(1),
        w2_scale=torch.ones(1),
        run_experts=lambda *args, **kwargs: ran.append(1),
        workspace_shapes=mx.MistralMxfp4TritonExperts.workspace_shapes,
    )
    shapes = experts.workspace_shapes(experts, 4, 8, 8, 2, 4, 4, None, None)
    assert shapes[:2] == ((0,), (0,))

    def apply():
        mx.MistralMxfp4TritonExperts.apply(
            experts,
            *[None] * 7,
            global_num_experts=4,
            expert_map=None,
            a1q_scale=None,
            a2_scale=None,
            workspace13=torch.zeros(sizes[0]),
            workspace2=torch.zeros(sizes[1]),
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )

    if stream == "side" and any(sizes):
        with pytest.raises(RuntimeError, match="shared scratch"):
            apply()
        assert not ran
    else:
        apply()
        assert ran
