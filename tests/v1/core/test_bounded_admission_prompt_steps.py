# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prompt-only steps of BoundedAdmissionScheduler (VLLM_ROCM_ML5_PROMPT_STEPS)."""

from collections import deque

import pytest

from vllm.v1.core.sched.bounded_admission import BoundedAdmissionScheduler
from vllm.v1.outputs import ModelRunnerOutput

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test

SWITCHES = ("PREFILL_GRAPH_1K", "PREFILL_GRAPH_4K", "PROMPT_STEPS")


class Admission(BoundedAdmissionScheduler):
    def __init__(self, *args, **kwargs):
        # The test config turns this off for a model without a real executor.
        kwargs["vllm_config"].scheduler_config.async_scheduling = True
        super().__init__(*args, **kwargs)


def run(monkeypatch, on, arrivals, max_tokens=40, seqs=16):
    """Steps as (prompt rows, decode rows). `arrivals` maps a step to prompt lengths."""
    for name in SWITCHES:
        monkeypatch.setenv(f"VLLM_ROCM_ML5_{name}", str(int(on)))
    scheduler = create_scheduler(
        async_scheduling=True,
        scheduler_cls=Admission,
        max_num_seqs=seqs,
        max_num_batched_tokens=16384,
    )
    steps, queue, left, n = [], deque(), {}, 0
    for step in range(400):
        for length in arrivals.get(step, ()):
            (req,) = create_requests(1, length, max_tokens=max_tokens, ignore_eos=True)
            req.request_id = f"r{n}"
            left[req.request_id] = max_tokens
            n += 1
            scheduler.add_request(req)
        if not scheduler.has_requests() and step > max(arrivals):
            break
        out = scheduler.schedule()
        new = {r.req_id for r in out.scheduled_new_reqs}
        tokens = out.num_scheduled_tokens
        steps.append(
            (
                sum(t for r, t in tokens.items() if r in new),
                sum(t for r, t in tokens.items() if r not in new),
            )
        )
        queue.append(out)
        if len(queue) == 2 or not tokens:
            done = queue.popleft()
            ids = list(done.num_scheduled_tokens)
            for r in ids:
                left[r] -= 1
            scheduler.update_from_output(
                done, ModelRunnerOutput(req_ids=ids, sampled_token_ids=[[7]] * len(ids))
            )
    assert not any(left.values()), left
    return steps


def mixed(steps):
    return [s for s in steps if s[0] and s[1]]


def test_prompts_that_fill_a_graph_run_without_decodes(monkeypatch):
    arrivals = {0: [1024], 6: [1024], 9: [1024, 1024], 15: [1010]}
    assert len(mixed(run(monkeypatch, False, arrivals))) == 3
    steps = run(monkeypatch, True, arrivals)
    assert mixed(steps) == []
    assert [s[0] for s in steps if s[0]] == [1024, 1024, 2048, 1010]


def test_other_prompts_still_mix(monkeypatch):
    arrivals = {0: [1024], 5: [700], 9: [1024, 1000], 14: [1024] * 5}
    off, on = (run(monkeypatch, s, arrivals) for s in (False, True))
    assert off == on
    assert len(mixed(on)) == 3


def test_decodes_run_between_prompt_steps(monkeypatch):
    steps = run(monkeypatch, True, {0: [1024], **{i: [1024] for i in range(4, 12)}})
    held = [i for i, s in enumerate(steps) if s[0] and i > 0]
    assert mixed(steps) == []
    assert all(steps[i + 1][1] for i in held)
