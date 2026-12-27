# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in burst admission on Released. No hold while any requests are active."""

import json
import os
import queue
import sys
import time
from pathlib import Path

from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class Burst(AsyncScheduler):
    delay = 0.012
    held = None

    def add_request(self, request):
        idle = not self.requests
        super().add_request(request)
        if idle:
            self.held = self.hold()

    def hold(self):
        if self.delay:
            # Let the input thread enqueue peers before the engine drains its queue.
            time.sleep(self.delay)
        return [self.delay, -1]


def _input_queue():
    """The engine core's input queue, found from the calling frames."""
    frame = sys._getframe(2)
    for _ in range(12):
        if frame is None:
            return None
        owner = frame.f_locals.get("self")
        found = getattr(owner, "input_queue", None)
        if isinstance(found, queue.Queue):
            return found
        frame = frame.f_back
    return None


class Gather(Burst):
    """Hold an idle engine's first add until arrivals go quiet.

    Every poll adds nothing to the step. The idle engine waits at least
    `quiet` and at most `limit` seconds, then drains the queue as usual.
    Falls back to Burst's fixed delay if the queue is not reachable.
    """

    quiet = 0.005
    limit = 0.040
    poll = 0.0005
    _queue = None

    def hold(self):
        if self._queue is None:
            self._queue = _input_queue() or False
        q = self._queue
        if q is False:
            return super().hold()
        start = last = time.monotonic()
        seen = q.qsize()
        while True:
            time.sleep(self.poll)
            now = time.monotonic()
            size = q.qsize()
            if size != seen:
                seen, last = size, now
            if now - last >= self.quiet or now - start >= self.limit:
                return [now - start, seen]


class Trace(Burst):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.log = (Path(os.environ["RESULTS"]) / "steps.jsonl").open("w", buffering=1)
        self.steps = {}

    def add_request(self, request):
        start = time.time_ns()
        self.held = None
        super().add_request(request)
        row = [start, "add", request.request_id, request.arrival_time]
        if self.held is not None:
            row.append(self.held)
        print(json.dumps(row), file=self.log)

    def schedule(self, throttle_prefills=False):
        result = super().schedule(throttle_prefills)
        if result.total_num_scheduled_tokens:
            self.steps[id(result)] = [
                time.time_ns(),
                "step",
                list(result.num_scheduled_tokens.values()),
                [r.req_id for r in result.scheduled_new_reqs],
            ]
        return result

    def update_from_output(self, scheduler_output, model_runner_output):
        result = super().update_from_output(scheduler_output, model_runner_output)
        row = self.steps.pop(id(scheduler_output), None)
        if row:
            ends = time.time_ns()
            tokens = {
                o.request_id: len(o.new_token_ids)
                for group in result.values()
                for o in group.outputs
                if o.new_token_ids
            }
            print(json.dumps([*row, ends, tokens]), file=self.log)
        return result


class Baseline(Trace):
    delay = 0.0


class GatherTrace(Trace, Gather):
    pass
