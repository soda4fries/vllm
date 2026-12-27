# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cold-start packed MXFP8 for Nano on R9700 TP2. Unqualified."""

from functools import partial

import torch

from vllm import envs
from vllm.config import get_current_vllm_config
from vllm.config.quantization import quant_key_name
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from . import dense_mx8 as shared
from .dense_policy import HEAD, MX8, plan
from .gfx1201_draft import DRAFT_VOCAB_SHA256, load_draft_vocab
from .gfx1201_mx8_kernel import (
    HEAD_ROWS,
    K_LOCAL,
    check_shape,
    project,
    validate_scales,
)

logger = init_logger(__name__)


def validate_recipe(config):
    spec = config.speculative_config
    extra = config.additional_config
    if not isinstance(extra, dict):
        raise ValueError("Expected Nano additional_config dictionary")
    path = extra.get("gfx1201_draft_vocab")
    if (
        config.cache_config.cache_dtype != "fp8_ds_mla"
        or config.lora_config is not None
        or extra.get("draft_head_prefix_size") is not None
        or envs.VLLM_RELOAD_MODE != "layerwise"
        or envs.VLLM_ROCM_LOSSLESS_PACK
    ):
        raise ValueError("Expected gfx1201 TP2 layerwise Nano profile with FP8 KV")
    if spec is None:
        if path is not None:
            raise ValueError("AR must not request a draft vocabulary")
        return
    q = spec.draft_lm_head_quantization
    if (
        spec.method != "mtp"
        or spec.num_speculative_tokens not in (2, 3)
        or spec.kv_cache_dtype != "bfloat16"
        or q is None
        or quant_key_name(q.weight) != "int4_per_group_32_asym"
        or q.activation is not None
        or q.hadamard_size is not None
        or (spec.num_speculative_tokens == 3 and not path)
        or (path is not None and not path)
    ):
        raise ValueError(
            "Expected R9700 MTP2 or compact MTP3 with INT4 g32 and BF16 draft KV"
        )
    return path


def _check_tensor(tensor, shape, dtype):
    if (
        tensor.shape != shape
        or tensor.dtype != dtype
        or tensor.is_meta
        or not tensor.is_contiguous()
        or tensor.untyped_storage().nbytes() != tensor.nbytes
    ):
        raise ValueError(f"Expected exactly {shape} {dtype} in its own storage")


def prepare_greedy_head(model):
    """Certify the packed target head and warm the greedy exchange, if selected."""
    if (
        envs.VLLM_ROCM_GFX1201_CERTIFIED_HEAD == "off"
        and not envs.VLLM_ROCM_ML5_GFX1201_GREEDY_GATHER
        and not envs.VLLM_ROCM_ML5_GFX1201_GREEDY_VERIFY
    ):
        return
    head = model.get_submodule(HEAD.removeprefix("language_model."))
    if envs.VLLM_ROCM_GFX1201_CERTIFIED_HEAD != "off":
        from .gfx1201_certified import register

        processor = model.logits_processor
        if (
            processor.scale != 1.0
            or processor.soft_cap is not None
            or processor.org_vocab_size != 2 * HEAD_ROWS
        ):
            raise ValueError("The certified head needs unscaled full-size logits")
        register(head, head.weight_scale)
    if (
        envs.VLLM_ROCM_ML5_GFX1201_GREEDY_GATHER
        or envs.VLLM_ROCM_ML5_GFX1201_GREEDY_VERIFY
    ):
        from .gfx1201_greedy_gather import warm_up

        warm_up(head.weight.device)


class PackedHead(shared.PackedHead):
    def apply(self, layer, x, bias=None):
        cert = getattr(layer, "_gfx1201_certified", None)
        if cert is not None and bias is None and (y := cert.greedy(x)) is not None:
            return y
        return super().apply(layer, x, bias)

    def process_weights_after_loading(self, layer):
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        check_shape(*layer.weight.shape, True)
        rank = get_tensor_model_parallel_rank()
        indices = layer.shard_indices
        if (
            rank not in (0, 1)
            or indices.org_vocab_start_index != rank * HEAD_ROWS
            or indices.org_vocab_end_index != (rank + 1) * HEAD_ROWS
        ):
            raise ValueError("Wrong TP2 target shard order")
        if layer.tp_size != 2:
            raise ValueError("Expected TP2 head")
        rows = None
        cfg = get_current_vllm_config()
        path = validate_recipe(cfg)
        if self.stage_head != bool(cfg.speculative_config):
            raise ValueError("Incorrect R9700 proposal staging mode")
        if path:
            _, rows = load_draft_vocab(
                path, HEAD_ROWS * 2, rank, expected_sha256=DRAFT_VOCAB_SHA256
            )
            if rows.numel() != 32768:
                raise ValueError("Expected 32768 local proposal rows")
        super().process_weights_after_loading(layer)
        if not self.stage_head:
            return
        if rows is not None:
            # The draft loader verifies the same global vocabulary independently.
            # Retain only its original BF16 shard until the MTP body loads.
            try:
                self.draft_source = self.draft_source.index_select(
                    0, rows.to(self.draft_source.device)
                )
                self.draft_source_rows = rows
            except Exception:
                del self.draft_source
                raise
        source = self.draft_source
        _check_tensor(
            source, (32768 if rows is not None else HEAD_ROWS, K_LOCAL), torch.bfloat16
        )
        logger.info(
            "gfx1201 rank %d staged %d BF16 proposal rows (%d bytes)",
            rank,
            source.shape[0],
            source.nbytes,
        )

    def check_draft_copy(self, head):
        n = self.draft_source.shape[0]
        _check_tensor(head.weight, (n, K_LOCAL // 2), torch.int8)
        _check_tensor(head.weight_scale, (n, K_LOCAL // 32), torch.bfloat16)
        _check_tensor(head.weight_zero_point, (n // 8, K_LOCAL // 32), torch.int32)
        if list(head.buffers()) or head.org_vocab_size != n * 2:
            raise ValueError("Unexpected INT4 draft cache or vocabulary")
        logger.info("gfx1201 validated INT4 proposal shard %dx%d", n, K_LOCAL)


class PackedConfig(shared.PackedConfig):
    def __init__(self, args, draft=False, backend=shared.BACKEND):
        if backend not in (shared.BACKEND, "rdna_exact"):
            raise ValueError("Unknown R9700 MX8 backend")

        super().__init__(
            args, "gfx1201", 2, draft, partial(project, exact=backend == "rdna_exact")
        )
        self.backend = backend

    def _get_method_cls(self, spec, table, layer_cls):
        cls = super()._get_method_cls(spec, table, layer_cls)
        return PackedHead if cls is shared.PackedHead else cls

    def get_quant_method(self, layer, prefix):
        method = super().get_quant_method(layer, prefix)
        if method is not None:
            check_shape(*method.shape, prefix == HEAD)
        return method

    def audit(self, model):
        total = super().audit(model)
        for name in self.expected:
            layer = model.get_submodule(name.removeprefix("language_model."))
            if layer.tp_size != 2:
                raise ValueError("Expected TP2 for all R9700 projections")
            if self.backend == "rdna_exact":
                validate_scales(layer.weight, layer.weight_scale)
        released = plan(MX8, "gfx1201", 2).keys() - self.expected.keys()
        if released:
            for name in released:
                layer = model.get_submodule(name.removeprefix("language_model."))
                if (
                    not isinstance(layer.quant_method, UnquantizedLinearMethod)
                    or layer.tp_size != 2
                    or layer.weight.dtype != torch.bfloat16
                    or layer.weight.shape != (9216, K_LOCAL)
                ):
                    raise ValueError(f"Expected Released GDP input at {name}")
            logger.info("gfx1201 packed verified %d BF16 GDP inputs", len(released))
        if self.backend == "rdna_exact":
            from .dense_max import attach_gdp_panels

            prepare_greedy_head(model)
            attach_gdp_panels(model)
        if (
            self.backend == "rdna_exact"
            and envs.VLLM_ROCM_ML5_GFX1201_JIT_WARMUP
            and (rows := envs.VLLM_ROCM_ML5_GFX1201_MX8_WARMUP_ROWS) != "off"
            and any(n.endswith(".wqkv_gate") for n in self.expected)
        ):
            from .gfx1201_warmup import warm_mx8_gdp

            # Every audited TP2 GDP shard uses the same local layout.
            name = next(n for n in self.expected if n.endswith(".wqkv_gate"))
            gate = model.get_submodule(name.removeprefix("language_model."))
            budget = get_current_vllm_config().scheduler_config.max_num_batched_tokens
            warm_mx8_gdp(gate, rows, budget)
        return total
