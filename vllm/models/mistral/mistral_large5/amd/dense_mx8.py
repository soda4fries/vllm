# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cold-start ML5 W8A16. The packed projection is loaded on demand."""

from collections.abc import Callable

import torch

from vllm.config.quantization import QuantSpec
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.layers.quantization.online.fp8 import OnlineLinearBase
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8StaticChannelSym,
    kInt4Static32Asym,
    kMxfp8Static,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.utils import replace_parameter

from .dense_policy import HEAD, MX8, packed_plan, plan

BACKEND = "mxfp8_w8a16_linear"


def load_projection():
    from vllm.model_executor.kernels.linear.mxfp8.mxfp8_w8a16_triton import (
        mxfp8_w8a16_linear,
    )

    return mxfp8_w8a16_linear


def packed_config(args, config, opts, tp):
    gpu = opts["gpu"]
    spec = config.speculative_config
    if spec:
        draft = kFp8StaticChannelSym if gpu == "gfx950" else kInt4Static32Asym
        if spec.draft_lm_head_quantization != QuantSpec(
            weight=draft
        ) or spec.num_speculative_tokens not in (1, 2, 3):
            raise ValueError("Unexpected Nano draft recipe")
    kv = "bfloat16" if gpu == "gfx950" and tp == 2 else "fp8_ds_mla"
    if config.cache_config.cache_dtype != kv:
        raise ValueError("Unexpected Nano KV policy")
    if opts["tier"] != MX8:
        from .dense_mixed import mixed_config

        return mixed_config(args, opts, tp, bool(spec))
    if gpu == "gfx1201":
        from .gfx1201_mx8 import PackedConfig as R9700Config

        if tp != 2:
            raise ValueError("R9700 requires TP2")
        backend = opts.get("backend", BACKEND)
        return R9700Config(args, bool(spec), backend)
    cache_layers = None
    if gpu == "gfx1151":
        from .rdna_gdp import strix_projection, wide_gdp_cache_layers

        cache_layers = wide_gdp_cache_layers(opts)
        project = strix_projection(wide_gdp=cache_layers is not None)
    else:
        project = load_projection()
    return PackedConfig(
        args, gpu, tp, bool(spec), project, opts.get("packed_map"), cache_layers
    )


@torch.no_grad()
def pack(source):
    """Bound transient conversion memory independently of vocabulary size."""
    if source.is_meta or source.dtype != torch.bfloat16 or source.ndim != 2:
        raise ValueError("Expected materialized BF16 matrix")
    n, k = source.shape
    if not n or not k or k % 32:
        raise ValueError("Expected complete MX8 blocks")
    values = torch.empty((n, k), device=source.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((n, k // 32), device=source.device, dtype=torch.uint8)
    valid = torch.ones((), dtype=torch.bool, device=source.device)
    for start in range(0, n, 2048):
        rows = slice(start, start + 2048)
        tile = source[rows].contiguous()
        valid &= tile.isfinite().all()
        q, s = mxfp8_e4m3_quantize(tile)
        # A finite E4M3 value can overflow when the block scale is applied.
        peak = q.float().view(-1, k // 32, 32).abs().amax(-1)
        valid &= (s != 255).all() & (
            peak * torch.exp2(s.float() - 127)
        ).isfinite().all()
        values[rows].copy_(q)
        scales[rows].copy_(s)
    if not valid.item():
        raise ValueError("Nonfinite Nano source or packed output")
    return values, scales


class PackedLinear(OnlineLinearBase):
    accepts_activation_override = True
    activation_quant_key = None
    fp32_logits = False
    processed = False
    stage_head = False
    shape: tuple[int, int]
    gpu: str
    project: Callable[..., torch.Tensor]

    def __init__(self, activation_quant_key=None):
        super().__init__()
        if activation_quant_key is not None:
            raise ValueError("Nano MX8 requires BF16 activation")

    def process_weights_after_loading(self, layer):
        if self.processed:
            if getattr(layer, "_already_called_process_weights_after_loading", False):
                return
            raise ValueError("Nano packed MX8 supports cold starts only")
        source = layer.weight
        if (
            self.requantization_source is not None
            or source.shape != self.shape
            or getattr(layer, "bias", None) is not None
        ):
            raise ValueError("Wrong Nano BF16 source shard")
        # Online replacement rebinds the parameter on a dtype change. Retain
        # just the original shard until MTP consumes it, without a second copy.
        original = source.detach() if self.stage_head else None
        q, scales = pack(source)
        replace_parameter(layer, "weight", q)
        replace_parameter(layer, "weight_scale", scales)
        if original is not None:
            if original.data_ptr() == layer.weight.data_ptr():
                raise ValueError("MXFP8 target overwrote the BF16 proposal source")
            self.draft_source = original
        layer.input_scale = None
        layer._already_called_process_weights_after_loading = True
        self.processed = True

    def apply(self, layer, x, bias=None):
        if (
            not self.processed
            or bias is not None
            or x.dtype != torch.bfloat16
            or x.shape[-1] != self.shape[1]
            or x.device != layer.weight.device
        ):
            raise ValueError("Invalid Nano W8A16 dispatch")
        flat = x.reshape(-1, self.shape[1])
        dtype = torch.float32 if self.fp32_logits else torch.bfloat16
        panel = getattr(layer, "_ml5_gdp_panel", None)
        if panel is None:
            out = self.project(
                flat, layer.weight, layer.weight_scale, arch=self.gpu, out_dtype=dtype
            )
        else:
            out = torch.ops.vllm.ml5_strix_mx8_gdp(
                flat, layer.weight, layer.weight_scale, panel, wide_gdp=True
            )
        if (
            not isinstance(out, torch.Tensor)
            or out.dtype != dtype
            or out.device != x.device
            or out.shape != (flat.shape[0], self.shape[0])
        ):
            raise ValueError("Invalid Nano W8A16 projection output")
        return out.reshape(*x.shape[:-1], self.shape[0])


class PackedHead(PackedLinear):
    supports_lm_head = True
    fp32_logits = True


class PackedConfig(OnlineQuantizationConfig):
    description: str
    backend = BACKEND

    def __init__(
        self, args, gpu, tp, draft, project, packed_map=None, cache_layers=None
    ):
        super().__init__(args)
        self.gpu = gpu
        self.tp = tp
        self.draft = draft
        self.project = project
        self.expected = packed_plan(gpu, tp, packed_map)
        self.selective = isinstance(packed_map, list)
        self.cache_layers = cache_layers
        if cache_layers is not None and not 0 <= cache_layers < len(self.expected):
            raise ValueError("GDP panel cache exceeds packed GDP layer count")

    def _get_method_cls(self, spec, table, layer_cls):
        if (
            spec is None
            or spec.weight != kMxfp8Static
            or "activation" not in spec.fields_set
            or spec.activation is not None
            or spec.hadamard_size is not None
        ):
            raise ValueError("Use MXFP8 with explicit null activation and no rotation")
        return PackedHead if issubclass(layer_cls, ParallelLMHead) else PackedLinear

    def get_quant_method(self, layer, prefix):
        method = super().get_quant_method(layer, prefix)
        if method is None:
            return None
        if (
            not isinstance(method, PackedLinear)
            or prefix not in self.expected
            or (prefix == HEAD) != isinstance(method, PackedHead)
        ):
            raise ValueError(f"Unexpected packed target {prefix}")
        method.gpu = self.gpu
        method.project = self.project
        method.stage_head = self.draft and prefix == HEAD
        method.shape = self.shard(prefix)
        return method

    def shard(self, name):
        return ((262144 if name == HEAD else 18432) // self.tp, 3072)

    def expected_method(self, name):
        return PackedLinear

    def audit(self, model):
        actual = {
            "language_model." + path: mod
            for path, mod in model.named_modules(remove_duplicate=False)
            if isinstance(getattr(mod, "quant_method", None), PackedLinear)
        }
        if actual.keys() != self.expected.keys() or HEAD not in actual:
            raise ValueError("Packed target set does not match the Nano plan")
        if self.selective:
            from vllm.model_executor.layers.linear import UnquantizedLinearMethod

            gdp = plan(MX8, self.gpu, self.tp, "gdp8")
            for name in gdp.keys() - actual.keys():
                layer = model.get_submodule(name.removeprefix("language_model."))
                if (
                    type(layer.quant_method) is not UnquantizedLinearMethod
                    or layer.weight.dtype != torch.bfloat16
                    or layer.weight.shape != self.shard(name)
                ):
                    raise ValueError(f"Expected original BF16 GDP input: {name}")
            init_logger(__name__).info(
                "Experimental packed MX8 GDP layers: %s",
                [int(n.split(".")[3]) for n in gdp if n in actual],
            )
        total = 0
        warmed = False
        cache_count = self.cache_layers or 0
        cache_bytes = 0
        for name, layer in actual.items():
            method = layer.quant_method
            n, k = self.shard(name)
            if (
                not method.processed
                or method.shape != (n, k)
                or method.gpu != self.gpu
                or method.project is not self.project
                or method.fp32_logits != (name == HEAD)
                or method.activation_quant_key is not None
                or layer.input_scale is not None
                or set(dict(layer.named_parameters(recurse=False)))
                != {"weight", "weight_scale"}
                or list(layer.buffers(recurse=False))
            ):
                raise ValueError(f"Invalid packed method or extra storage: {name}")
            for param, shape, dtype in (
                (layer.weight, (n, k), torch.float8_e4m3fn),
                (layer.weight_scale, (n, k // 32), torch.uint8),
            ):
                if (
                    param.is_meta
                    or param.device != layer.weight.device
                    or param.dtype != dtype
                    or param.shape != shape
                    or not param.is_contiguous()
                    or param.untyped_storage().nbytes() != param.numel()
                ):
                    raise ValueError(f"Invalid packed shard or storage: {name}")
                total += param.numel()
            if self.gpu == "gfx1151" and layer.weight.is_cuda:
                from .rdna_gdp import validate_scales, warm_wide

                for start in range(0, n, 18432):
                    rows = slice(start, start + 18432)
                    validate_scales(layer.weight[rows], layer.weight_scale[rows])
                if name != HEAD and self.cache_layers is not None and not warmed:
                    warm_wide(layer.weight, layer.weight_scale)
                    warmed = True
                if name != HEAD and cache_count:
                    from vllm.model_executor.kernels.linear.mxfp8 import rdna_mx8_wide

                    # This path supports cold starts only. Keep the buffer on
                    # the owning layer, with a lifetime matching its weights.
                    panel = torch.empty_like(layer.weight, dtype=torch.bfloat16)
                    rdna_mx8_wide._expand(layer.weight, layer.weight_scale, panel)
                    layer.register_buffer("_ml5_gdp_panel", panel, persistent=False)
                    cache_bytes += panel.nbytes
                    cache_count -= 1
            stage = getattr(method, "draft_source", None)
            if self.draft and name == HEAD:
                rows = getattr(method, "draft_source_rows", None)
                staged_n = n if rows is None else rows.numel()
                if (
                    stage is None
                    or stage.dtype != torch.bfloat16
                    or stage.shape != (staged_n, k)
                    or stage.device != layer.weight.device
                ):
                    raise ValueError("Missing original proposal shard")
            elif stage is not None:
                raise ValueError("Unexpected BF16 staging")
        if cache_bytes:
            init_logger(__name__).info(
                "Strix wide GDP cached panel bytes=%d", cache_bytes
            )
        init_logger(__name__).warning(
            "%s | W8A16=%s packed_bytes=%d proposal_staged=%s",
            self.description,
            ("strix_gdp_exact+" if len(actual) > 1 else "") + "strix_head_exact"
            if self.gpu == "gfx1151"
            else self.backend,
            total,
            self.draft,
        )
        return total


@torch.no_grad()
def register_certified_mx8(model: torch.nn.Module) -> None:
    """Run after lossless packing so proxy construction misses the load peak."""
    for layer in model.modules():
        method = getattr(layer, "quant_method", None)
        if isinstance(method, PackedHead) and method.gpu == "gfx1151":
            from .certified_head_strix import register_mx8

            torch.accelerator.empty_cache()
            register_mx8(layer)
