# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in FCFS prefill batching for busy single-rank async decode."""

from itertools import islice

from vllm import envs
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy


class BoundedAdmissionScheduler(AsyncScheduler):
    """Coalesce small refills while a wide decode batch is active.

    Measure head age in scheduling steps so identical request arrivals by
    step make identical decisions, independent of the speed of a host.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if (
            not self.scheduler_config.async_scheduling
            or self.parallel_config.world_size_across_dp != 1
            or self.policy != SchedulingPolicy.FCFS
            or self.scheduler_config.prefill_schedule_interval != 1
        ):
            raise ValueError(
                "Bounded admission requires single-rank async FCFS with "
                "prefill_schedule_interval=1"
            )
        self._head_id: str | None = None
        self._head_step = 0
        self._prompt_steps = envs.VLLM_ROCM_ML5_PROMPT_STEPS
        self._last_prompt_step = -1
        self._prompt_steps_from = 0

    def _defer_small_prefill(self) -> bool:
        active = len(self.running)
        if (
            active < 48
            or self.prefill_capacity_bound
            or self.prefill_kv_stopped
            or self.deferred_waiting
            or self.kv_holding_waiting
            or self.async_kv_waiting
        ):
            return False

        head = self.waiting.peek_request()
        if head.request_id != self._head_id:
            self._head_id = head.request_id
            self._head_step = self.current_step
        age = self.current_step - self._head_step
        limit = 6 if active >= 60 else 3 if active >= 56 else 1
        if age >= limit or any(req.is_prefill_chunk for req in self.running):
            return False

        # A large backlog already amortizes the cost of a mixed forward.
        remaining = 8192 if age < 2 else 4096
        for req in self.waiting:
            rows = self.prefill_estimator.num_prefill_tokens(req)
            if rows <= 1 or rows >= remaining:
                return False
            remaining -= rows
        return True

    def _fills_prompt_graph(self) -> bool:
        """Whether the waiting prompts alone are worth a step without decodes.

        A step that mixes prompts and decodes has no graph, and the host needs
        longer to launch it than a prompt graph plus a decode graph take.
        """
        if (
            not self.running
            or self.current_step < self._prompt_steps_from
            or self.prefill_capacity_bound
            or self.prefill_kv_stopped
            or self.deferred_waiting
            or self.kv_holding_waiting
            or self.async_kv_waiting
            or any(req.is_prefill_chunk for req in self.running)
        ):
            return False
        from vllm.models.mistral.mistral_large5.amd import gfx950_prompt_graph

        free = self.max_num_running_reqs - len(self.running)
        rows = sum(
            self.prefill_estimator.num_prefill_tokens(req)
            for req in islice(self.waiting, max(free, 0))
        )
        return gfx950_prompt_graph.fits(rows)

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if not self.waiting:
            self._head_id = None
        elif self._defer_small_prefill():
            throttle_prefills = True
        elif self._prompt_steps and self._fills_prompt_graph():
            if self.current_step == self._last_prompt_step:
                # Let the decodes run between two prompt steps.
                return super().schedule(True)
            # schedule() advances current_step before it reads this field.
            self._last_prompt_step = self.current_step + 1
            for req in self.running:
                req.next_decode_eligible_step = max(
                    req.next_decode_eligible_step, self.current_step + 2
                )
            output = super().schedule(throttle_prefills)
            if not output.scheduled_new_reqs:
                # The prompts did not get in. Mix as usual for a while.
                self._prompt_steps_from = self.current_step + 64
            return output
        return super().schedule(throttle_prefills)
