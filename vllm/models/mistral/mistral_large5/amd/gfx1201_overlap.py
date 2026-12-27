# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check gfx1201 expert fork ordering after Inductor has fused the residual read."""

from functools import partial

import torch
from torch._inductor.custom_graph_pass import CustomSchedulerPass, get_hash_for_files
from torch._inductor.virtualized import V


def _emit_mark(wrapper, *, emit, mark, shortcut):
    if shortcut not in V.graph.scheduler.available_buffer_names:
        raise RuntimeError("ML5 shortcut producer must precede ml5_mark")
    emit(wrapper)
    # Record the actual address before the consumer piece can copy its input.
    wrapper.writeline(f"{mark}.marked_shortcut_ptr = {shortcut}.data_ptr()")


class ShortcutOrder(CustomSchedulerPass):
    def uuid(self):
        return get_hash_for_files((__file__,)).hex()

    def __call__(self, nodes):
        for node in nodes:
            op = getattr(node, "node", None)
            if (
                op is None
                or getattr(op, "op_overload", None)
                is not torch.ops.vllm.ml5_mark.default
            ):
                continue

            # The split graph returns (shortcut, mark) for ml5_late_fork.
            # Both residual outputs must be written by the same launch.
            mark = op.get_name()
            outputs = V.graph.get_output_names()
            if mark not in outputs or outputs[0] == mark:
                raise RuntimeError("Missing ML5 shortcut output before ml5_mark")
            shortcut = outputs[outputs.index(mark) - 1]
            mixer = op.inputs[0]
            normed = mixer.get_name()
            if (
                shortcut == normed
                or shortcut not in V.graph.name_to_buffer
                or V.graph.name_to_buffer[shortcut].get_size() != mixer.get_size()
                or not any(
                    {shortcut, normed}.issubset(producer.get_buffer_names())
                    for producer in nodes
                )
            ):
                raise RuntimeError("ML5 shortcut must be fused with the mixer input")
            node.codegen = partial(
                _emit_mark, emit=node.codegen, mark=mark, shortcut=shortcut
            )
        return nodes
