# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in verification trunk for the single-request TP2 MTP3 capture."""

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.models.mistral.mistral_large5.amd.gdp import MistralGDPAttention
from vllm.models.mistral.mistral_large5.amd.moe import MistralLatentMoE
from vllm.utils.torch_utils import direct_register_custom_op

from . import residual

direct_register_custom_op("a4_write_read", residual.fused, fake_impl=residual.fake)


def boundary(streams, pending, reader, norm, second, norm2, backend):
    if pending is not None:
        writer, update = pending
        if backend != "off":
            assert norm2 is None or norm.variance_epsilon == norm2.variance_epsilon
            streams, x, y = torch.ops.vllm.a4_write_read(
                streams,
                update,
                writer.write_logit,
                writer.retention_logit,
                reader.read_logit,
                norm.weight,
                second.read_logit if second is not None else None,
                norm2.weight if norm2 is not None else None,
                float(writer.max_forget),
                float(norm.variance_epsilon),
                backend,
            )
            return streams, x, y if second is not None else None
        streams = writer.write(streams, update)
    if second is None:
        return streams, reader.read_normed(streams, norm), None
    x, y = reader.read_normed_pair(streams, norm, second, norm2)
    return streams, x, y


class LocalBranch:
    prefill_overlap = False
    overlap_max_rows = 4

    def __init__(self, moe, side, index, trace, sequence):
        self.moe = moe
        self.side = side
        self.start = torch.cuda.Event()
        self.done = torch.cuda.Event()
        self.index = index
        self.trace = trace
        self.sequence = sequence

    def local_route(self, router, down):
        if torch.cuda.current_stream() != self.side:
            raise RuntimeError("Expected the M4 expert side stream")
        self.sequence.append(self.index)
        if self.trace:
            self.trace.tick(f"route.{self.index}.start")
        result = self.moe.local_route(router, down)
        if self.trace:
            self.trace.tick(f"route.{self.index}.end")
        return result


@support_torch_compile
class Verify(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        model: nn.Module,
        overlap: str,
        backend: str,
        trace,
        prefix: str = "",
    ):
        super().__init__()
        self.trunk = (model,)
        self.backend = backend
        self.profile = trace is not None
        self.forks = []
        self.sequence = []
        self.expected = ["reduce"]  # Token embedding.
        layers = vllm_config.compilation_config.static_forward_context
        side = torch.cuda.Stream() if overlap != "off" else None
        for i, layer in enumerate(model.layers):
            moe = layer.mlp
            kind = (
                "gdp" if isinstance(layer.self_attn, MistralGDPAttention) else "sparse"
            )
            fork = isinstance(moe, MistralLatentMoE) and overlap in ("both", kind)
            self.forks.append(fork)
            if fork:
                self.expected.append(i)
                if not (
                    moe.merge_reductions
                    and moe.tp2_router
                    and not moe.overlap
                    and not moe.prefill_overlap
                ):
                    raise ValueError("Requires local TP2 experts and merged reduction")
                name = f"a4.route.{i}"
                if name in layers:
                    raise ValueError(name)
                moe.name = name
                layers[name] = LocalBranch(moe, side, i, trace, self.sequence)
            self.expected.append("reduce")
            if moe is not None:
                self.expected.append("reduce")

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        model = self.trunk[0]
        x = (
            inputs_embeds
            if inputs_embeds is not None
            else model.embed_input_ids(input_ids)
        )
        streams = x.repeat(1, 3)
        pending = None
        for i, layer in enumerate(model.layers):
            attn = layer.attention_wide_residual
            moe = layer.mlp if isinstance(layer.mlp, MistralLatentMoE) else None
            streams, x, shortcut = boundary(
                streams,
                pending,
                attn,
                layer.input_layernorm,
                moe.shortcut_wide_residual if moe is not None else None,
                moe.shortcut_norm if moe is not None else None,
                self.backend,
            )
            local = None
            if self.forks[i]:
                local = moe.fork(shortcut)
            linear = isinstance(layer.self_attn, MistralGDPAttention)
            label = "gdp" if linear else "sparse"
            if self.profile:
                torch.ops.vllm.a4_tick(x, f"{label}.{i}.start")
            if linear:
                update = layer.self_attn(positions, x)
            else:
                update = layer.self_attn(x, normed_hidden_states=x)
            if self.profile:
                torch.ops.vllm.a4_tick(update, f"{label}.{i}.end")
            pending = attn, update
            if layer.mlp is None:
                continue
            writer = layer.ffn_wide_residual
            streams, ffn, _ = boundary(
                streams,
                pending,
                writer,
                layer.post_attention_layernorm,
                None,
                None,
                self.backend,
            )
            label = "experts" if moe is not None else "dense"
            if self.profile:
                torch.ops.vllm.a4_tick(ffn, f"{label}.{i}.start")
            if moe is not None:
                routed, shared = moe(ffn, shortcut, shortcut, local)
                update = routed + shared
            else:
                update = layer.mlp(ffn)
            if self.profile:
                torch.ops.vllm.a4_tick(update, f"{label}.{i}.end")
            pending = writer, update
        _, result, _ = boundary(
            streams,
            pending,
            model.wide_residual_readout,
            model.norm,
            None,
            None,
            self.backend,
        )
        return result
