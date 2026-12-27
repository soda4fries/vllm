# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Select packed ML5 methods or isolated BF16-expanded sensitivity screens."""

import torch
import torch.nn.functional as F

from vllm import envs
from vllm.config import get_current_vllm_config
from vllm.config.quantization import quant_key_name
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.layers.quantization.online.fp8 import OnlineLinearBase
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
    dequantize_mxfp4_e8m0,
    downcast_to_mxfp,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    dequant_mxfp8_to_bf16,
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp4Static,
    kMxfp8Dynamic,
    kMxfp8Static,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.utils import replace_parameter

from .dense_mx8 import PackedConfig, packed_config
from .dense_policy import HEAD, LAYERS, MX8, PATTERN, plan, startup, validate
from .rdna_decode import GFX950, GFX1151, GFX1201


def _mx8_roundtrip(x):
    values, scales = mxfp8_e4m3_quantize(x.contiguous())
    return dequant_mxfp8_to_bf16(values, scales)


class ScreenLinear(OnlineLinearBase):
    accepts_activation_override = True
    mx4 = False
    fp32_logits = False

    def __init__(self, activation_quant_key=None):
        super().__init__()
        self.activation_quant_key = activation_quant_key
        self.processed = False
        self.stage_head = self.fp32_logits and bool(
            get_current_vllm_config().speculative_config
        )

    def process_weights_after_loading(self, layer):
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        if self.processed:
            raise ValueError("Use a fresh process for each Nano screen")
        source = self.get_weight_for_quantization(layer)
        if source.dtype != torch.bfloat16 or source.is_meta:
            raise ValueError("Nano requires a materialized BF16 source")
        if self.stage_head:
            # replace_parameter can overwrite BF16 storage in place.
            original = source.detach().clone()
        if not source.isfinite().all():
            raise ValueError("Nonfinite Nano source")
        result = torch.empty_like(source)
        for src, dst in zip(source.split(2048), result.split(2048)):
            if self.mx4:
                w, s, _ = downcast_to_mxfp(src.contiguous(), axis=-1)
                dst.copy_(dequantize_mxfp4_e8m0(w, s, source.dtype))
            else:
                dst.copy_(_mx8_roundtrip(src))
        if not result.isfinite().all():
            raise ValueError("Nonfinite Nano weights")
        replace_parameter(layer, "weight", result)
        self.release_requantization_source_weights(layer)
        if self.stage_head:
            self.draft_source = original
        layer._already_called_process_weights_after_loading = True
        self.processed = True

    def apply(self, layer, x, bias=None):
        if self.activation_quant_key == kMxfp8Dynamic:
            x = _mx8_roundtrip(x)
        return F.linear(x, layer.weight, bias)


class ScreenMx4(ScreenLinear):
    mx4 = True


class ScreenHead(ScreenLinear):
    supports_lm_head = True
    fp32_logits = True

    def apply(self, layer, x, bias=None):
        if bias is not None:
            raise ValueError("Expected bias-free Nano head")
        if x.device.type == "cpu":
            return F.linear(x.float(), layer.weight.float())
        flat = x.reshape(-1, x.shape[-1])
        return torch.mm(flat, layer.weight.t(), out_dtype=torch.float32).reshape(
            *x.shape[:-1], -1
        )


class ScreenConfig(OnlineQuantizationConfig):
    expected: dict
    description: str

    def _get_method_cls(self, spec, table, layer_cls):
        if spec is None or "activation" not in spec.fields_set or spec.hadamard_size:
            raise ValueError("Specify Nano activation explicitly, without rotation")
        if spec.weight == kMxfp8Static and spec.activation is None:
            return ScreenHead if issubclass(layer_cls, ParallelLMHead) else ScreenLinear
        if spec.weight == kMxfp4Static and spec.activation in (None, kMxfp8Dynamic):
            return ScreenMx4
        raise ValueError(f"Unsupported Nano quantization {spec}")


def configure(config, opts):
    gpu = "gfx950" if GFX950 else "gfx1151" if GFX1151 else "gfx1201" if GFX1201 else ""
    tp = config.parallel_config.tensor_parallel_size
    scope = opts.get("scope")
    if scope is not None and (
        scope != "head8"
        or gpu != "gfx1201"
        or tp != 2
        or opts.get("screen") is not None
        or opts.get("backend") != "rdna_exact"
    ):
        raise ValueError("Packed head8 requires the gfx1201 TP2 RDNA backend")
    expected = plan(opts["tier"], gpu, tp, scope or opts.get("screen"))
    if "gdp_layers" in opts:
        layers = opts["gdp_layers"]
        if (
            gpu != "gfx1201"
            or tp != 2
            or opts["tier"] != MX8
            or scope is not None
            or opts.get("screen") is not None
            or opts.get("backend") != "rdna_exact"
            or not isinstance(layers, list)
            or not layers
            or any(type(i) is not int for i in layers)
            or len(set(layers)) != len(layers)
        ):
            raise ValueError("Invalid gfx1201 packed GDP selector")
        names = {f"{LAYERS}{i}.self_attn.wqkv_gate" for i in layers}
        if unknown := names - expected.keys():
            raise ValueError(f"Not Nano GDP inputs: {sorted(unknown)}")
        expected = {k: v for k, v in expected.items() if k in names or k == HEAD}
    model = config.model_config
    spec = config.speculative_config
    if (
        opts["gpu"] != gpu
        or model.hf_text_config.hybrid_layer_pattern != PATTERN
        or model.hf_text_config.tie_word_embeddings
        or model.dtype != torch.bfloat16
        or model.head_dtype != torch.float32
        or config.parallel_config.pipeline_parallel_size != 1
        or envs.VLLM_RELOAD_MODE == "direct"
        or (spec and spec.draft_lm_head_quantization is None)
    ):
        raise ValueError("Unsupported Nano dense configuration")
    native = config.quant_config
    online = native.online_quantization_config
    if not online or not online.args.targets or online.args.ignore:
        raise ValueError("Nano requires explicit online targets")
    if opts.get("screen"):
        screen = ScreenConfig(online.args)
        screen.expected = expected
    else:
        if scope and set(online.args.targets) != {HEAD}:
            raise ValueError("Packed head8 requires exactly the target head")
        if "gdp_layers" in opts and online.args.targets.keys() != expected.keys():
            raise ValueError("Explicit MX8 targets must match GDP selector and head")
        screen = packed_config(online.args, config, opts, tp)
        if scope or "gdp_layers" in opts:
            screen.expected = expected
    screen.packed_modules_mapping = native.packed_modules_mapping
    screen.description = startup(
        expected,
        opts,
        tp,
        config.cache_config.cache_dtype,
        config.num_speculative_tokens,
        spec.draft_lm_head_quantization if spec else "off",
    )
    native.online_quantization_config = screen
    return screen


def check_modules(model, screen):
    validate(
        screen.expected,
        (
            (
                name,
                (
                    quant_key_name(screen.args.targets[pattern].weight),
                    quant_key_name(screen.args.targets[pattern].activation),
                ),
            )
            for name, (_, _, pattern) in screen.quantized_layers.items()
        ),
    )
    if screen.unmatched_target_patterns:
        raise ValueError(f"Unmatched targets: {screen.unmatched_target_patterns}")
    targets = set()
    for name in screen.expected:
        path = name.removeprefix("language_model.")
        layer = model.get_submodule(path)
        method = layer.quant_method
        requant = path.endswith((".w1", ".w2"))
        packed = isinstance(screen, PackedConfig)
        if packed and tuple(layer.weight.shape) != screen.shard(name):
            raise ValueError(f"Unexpected local Nano shape: {name}")
        if not isinstance(
            method, screen.expected_method(name) if packed else ScreenLinear
        ) or (requant != (method.requantization_source is not None)):
            raise ValueError(f"Incorrect checkpoint source for {name}")
        targets.add(path)
        if name == HEAD and (
            layer.org_vocab_size != 262144
            or tuple(layer.weight.shape) != (262144 // layer.tp_size, 3072)
        ):
            raise ValueError("Unexpected target vocabulary shard")
    if isinstance(screen, PackedConfig):
        model._dense_packed = screen
    else:
        init_logger(__name__).warning(
            "%s | expanded BF16 screen only", screen.description
        )
    return targets
