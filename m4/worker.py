# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt in with --worker-cls m4.worker.Worker. Never replace a prefill graph."""

import hashlib
import json
import os
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import torch
from packaging.version import Version

from vllm.compilation.backends import set_model_tag
from vllm.config import CUDAGraphMode, set_current_vllm_config
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context
from vllm.v1.worker.gpu_worker import Worker as Base

from .warm import prime

LIMIT = 512


def validate(cfg):
    from vllm.models.mistral.mistral_large5.amd import rdna_decode

    p = cfg.parallel_config
    if not (
        rdna_decode.INVARIANT
        and Version(version("flydsl")) >= Version("0.4.1")
        and p.tensor_parallel_size == p.world_size_across_dp == 2
        and p.prefill_context_parallel_size == 1
        and not p.use_ubatching
        and not p.enable_expert_parallel
        and cfg.model_config.dtype == torch.bfloat16
        and cfg.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
        and cfg.speculative_config.method == "mtp"
        and cfg.additional_config["ml5_dense"]["backend"] == "rdna_exact"
    ):
        raise ValueError("M4 requires the gfx1201 TP2 invariant late16 profile")


class Worker(Base):
    active = False
    recording = False
    trace = None
    n = 0

    def load_model(self, *, load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        cfg = self.vllm_config
        validate(cfg)
        self.root = Path(os.environ["RESULTS"])
        self.lm = self.get_model().language_model
        self.overlap = os.getenv("A4_OVERLAP", "off")
        self.backend = os.getenv("A4_RESIDUAL", "off")
        self.mode = os.getenv("A4_TRACE", "off")
        self.warm = os.getenv("A4_WARM_ALL", "0") == "1"
        if self.warm:
            if (
                cfg.num_speculative_tokens != 2
                or (self.overlap, self.backend, self.mode) != ("off",) * 3
            ):
                raise ValueError("Use GDP warmup separately on the c8 MTP2 profile")
            return
        assert self.mode in ("off", "profile", "parity", "timing")
        assert self.overlap in ("off", "gdp", "sparse", "both")
        assert self.backend in ("off", "fly", "triton")
        assert cfg.num_speculative_tokens == 3 and len(self.lm.model.layers) == 40
        assert (
            self.lm.model.num_residual_streams == 3
            and not self.lm.model.residual_in_fp32
        )
        if self.mode == "profile":
            from .clock import Clock

            self.trace = Clock(LIMIT)
        if self.mode != "off":
            self._install()

    @contextmanager
    def _get_cudagraph_capture_context(self):
        with super()._get_cudagraph_capture_context():
            if self.warm or (
                self.trace is None and self.overlap == self.backend == "off"
            ):
                yield
                return
            from .model import Verify

            cfg = self.vllm_config
            with set_current_vllm_config(cfg), set_model_tag("a4_verify"):
                self.verify = Verify(
                    vllm_config=cfg,
                    model=self.lm.model,
                    overlap=self.overlap,
                    backend=self.backend,
                    trace=self.trace,
                )
            model = self.get_model()
            original = model.forward
            captures = []
            warmed = False
            comm = get_tp_group().device_communicator.rdna_comm
            reduce = comm.reduce

            def forward(
                input_ids,
                positions,
                intermediate_tensors=None,
                inputs_embeds=None,
                **kw,
            ):
                nonlocal warmed
                x = inputs_embeds if inputs_embeds is not None else input_ids
                if x is None or len(x) != 4 or intermediate_tensors is not None:
                    return original(
                        input_ids, positions, intermediate_tensors, inputs_embeds, **kw
                    )
                mode = get_forward_context().cudagraph_runtime_mode
                assert mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL)
                if mode == CUDAGraphMode.FULL and not warmed:
                    raise RuntimeError("Missing M4 eager warmup before capture")
                sizes = []
                main = torch.cuda.current_stream()
                self.verify.sequence.clear()

                def counted(t):
                    if torch.cuda.current_stream() != main:
                        raise RuntimeError("Unexpected collective on side stream")
                    self.verify.sequence.append("reduce")
                    key = f"ar.{len(sizes)}"
                    if self.trace:
                        self.trace.tick(key + ".start")
                    result = reduce(t)
                    if result is None:
                        raise RuntimeError("TP2 exchange declined M4")
                    sizes.append(t.numel())
                    if self.trace:
                        self.trace.tick(key + ".end")
                    return result

                with patch.object(comm, "reduce", counted):
                    result = self.verify(input_ids, positions, inputs_embeds)
                if mode == CUDAGraphMode.NONE:
                    warmed = True
                else:
                    if self.verify.sequence != self.verify.expected:
                        raise RuntimeError(f"M4 dispatch order {self.verify.sequence}")
                    captures.append(sizes)
                return result

            with patch.object(model, "forward", forward):
                yield
            if (
                len(captures) != 1
                or len(captures[0]) != 73
                or captures[0].count(4 * 3840) != 28
            ):
                raise RuntimeError(f"Unexpected TP2 exchange sequence {captures}")
            info = dict(
                sizes=captures[0],
                forks=self.verify.forks,
                backend=self.backend,
                overlap=self.overlap,
                profile=self.trace is not None,
            )
            (self.root / f"capture.{self.rank}.json").write_text(json.dumps(info))

    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        if self.warm:
            prime(self.lm, self.vllm_config, self.root / f"warm.{self.rank}.json")
        return result

    def _install(self):
        runner = self.model_runner
        self.events = [
            [torch.cuda.Event(enable_timing=True) for _ in range(6)]
            for _ in range(LIMIT)
        ]
        for events in self.events:
            for event in events:
                event.record()
        self.words = []
        self.starts = []
        self.first = False
        start = runner.step_timing.forward_start
        sample = runner.sample
        propose = runner.speculator.propose
        logits = runner.model_state.compute_sample_logits

        def project(*args, **kwargs):
            result = logits(*args, **kwargs)
            if self.active and self.mode == "parity" and self.first:
                self.words.append(result.clone())
                self.first = False
            return result

        def begin():
            if self.active:
                self.mark(0, "target.start")
            return start()

        def sampling(hidden, *args, **kwargs):
            if self.active:
                self.mark(1, "sample.start")
                if self.mode == "parity":
                    self.words.append(hidden.clone())
            result = sample(hidden, *args, **kwargs)
            if self.active:
                self.mark(2, "sample.end")
                if self.mode == "parity":
                    self.words.extend([result[1].clone(), result[2].clone()])
            return result

        def draft(*args, **kwargs):
            if self.active:
                self.mark(3, "draft.start")
            result = propose(*args, **kwargs)
            if self.active:
                self.mark(4, "draft.end")
            return result

        runner.step_timing.forward_start = begin
        runner.model_state.compute_sample_logits = project
        runner.sample = sampling
        runner.speculator.propose = draft

    def mark(self, i, label):
        self.events[self.n][i].record()
        if self.trace:
            self.trace.tick(label)

    def execute_model(self, scheduler_output):
        so = scheduler_output
        if self.mode != "off":
            if so.scheduled_new_reqs:
                name = so.scheduled_new_reqs[0].req_id
                if "a4-stop" in name:
                    self.recording = False
                    self.flush()
                    if self.mode == "parity":
                        self.mode = "timing"
                if "a4-start" in name:
                    self.recording = True
                if self.recording and self.mode == "parity":
                    self.starts.append(len(self.words))
                    self.first = True
            self.active = (
                self.recording
                and not so.scheduled_new_reqs
                and so.total_num_scheduled_tokens == 4
                and list(map(len, so.scheduled_spec_decode_tokens.values())) == [3]
            )
            if self.active:
                if self.n >= LIMIT:
                    raise RuntimeError("Trace capacity exceeded")
                if self.trace:
                    self.trace.index.fill_(self.n + 1)
        result = super().execute_model(so)
        if self.active:
            stat = self.model_runner.execute_model_state.cudagraph_stats
            assert stat.runtime_mode == "FULL" and stat.num_padded_tokens == 4
        return result

    def sample_tokens(self, grammar_output):
        result = super().sample_tokens(grammar_output)
        if self.active:
            self.mark(5, "window.end")
            if self.trace:
                self.trace.index.zero_()
            self.n += 1
            self.active = False
        return result

    def flush(self):
        torch.accelerator.synchronize()
        assert self.n >= 20
        events = self.events[: self.n]
        elapsed = [[r[0].elapsed_time(e) for e in r] for r in events]
        digest = [
            hashlib.sha256(x.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()
            for x in self.words
        ]
        data = dict(
            mode=self.mode,
            ms=elapsed,
            words=digest,
            starts=self.starts,
            ticks=self.trace.export(self.n) if self.trace else [],
        )
        (self.root / f"{self.mode}.{self.rank}.json").write_text(json.dumps(data))
        self.n = 0
        self.words.clear()
        self.starts.clear()
