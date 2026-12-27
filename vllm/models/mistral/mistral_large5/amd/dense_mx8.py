# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cold-start ML5 W8A16. The experimental projection kernel ships separately."""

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

from .dense_policy import HEAD, MX8, plan

BACKEND = "mxfp8_w8a16_linear"
GFX950_BACKEND = "flydsl_mx8_exact"


def _log_dispatch(kind: str, x: torch.Tensor, n: int) -> None:
    key = (kind, x.shape[0] if x.shape[0] <= 4 else "wide")
    if key not in _GFX950_SEEN:
        _GFX950_SEEN.add(key)
        init_logger(__name__).info(
            "Nano MX8 dispatch %s.%s N=%d M=%d", GFX950_BACKEND, kind, n, x.shape[0]
        )


def _gfx950_mx8(
    x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, fp32: bool
) -> torch.Tensor:
    from . import flydsl_mx8_exact as k

    if not fp32:
        raise ValueError("Nano gfx950 MX8 GDP input must use the paired launch")
    _log_dispatch("mx8_lm_head", x, w.shape[0])
    return k.mx8_lm_head(x, w, s)


def _gfx950_mx8_fake(x, w, s, fp32: bool):
    dtype = torch.float32 if fp32 else torch.bfloat16
    return x.new_empty((x.shape[0], w.shape[0]), dtype=dtype)


def _gfx950_gdp(
    x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, decay: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    from . import flydsl_mx8_exact as k

    _log_dispatch("mx8_gdp_input", x, w.shape[0] + decay.shape[0])
    return k.mx8_gdp_input(x, w, s, decay)


def _gfx950_gdp_fake(x, w, s, decay):
    return x.new_empty((x.shape[0], w.shape[0])), x.new_empty(
        (x.shape[0], decay.shape[0])
    )


_GFX950_SEEN: set = set()


def _gfx950_projection():
    from vllm.utils.torch_utils import direct_register_custom_op

    if not hasattr(torch.ops.vllm, "ml5_mx8_w8a16"):
        direct_register_custom_op(
            "ml5_mx8_w8a16", _gfx950_mx8, fake_impl=_gfx950_mx8_fake
        )
        direct_register_custom_op(
            "ml5_mx8_gdp_input", _gfx950_gdp, fake_impl=_gfx950_gdp_fake
        )

    def project(x, w, s, *, arch, out_dtype):
        if arch != "gfx950":
            raise ValueError("gfx950 MX8 kernel on another architecture")
        return torch.ops.vllm.ml5_mx8_w8a16(
            x.contiguous(), w, s, out_dtype == torch.float32
        )

    return project


def load_projection(gpu=None):
    # Import only for the opt-in. No generic/emulation fallback.
    if gpu == "gfx950":
        global BACKEND
        BACKEND = GFX950_BACKEND
        return _gfx950_projection()
    try:
        from nemo_quant_kernels.mxfp8_w8a16_triton import mxfp8_w8a16_linear
    except ImportError as exc:
        raise NotImplementedError(
            "Nano packed MX8 needs the separate W8A16 kernel bundle"
        ) from exc
    return mxfp8_w8a16_linear


def packed_config(args, config, opts, tp):
    if opts["tier"] != MX8:
        raise NotImplementedError("Packed Mixed integration pending")
    gpu = opts["gpu"]
    project = load_projection(gpu)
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
    subset = opts.get("packed")
    if subset not in (None, "head8", "late16", "late20", "combined8"):
        raise ValueError("Unsupported packed Nano MX8 map")
    return PackedConfig(args, gpu, tp, bool(spec), project, subset)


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
    gdp_pair = False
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
        out = self.project(
            flat, layer.weight, layer.weight_scale, arch=self.gpu, out_dtype=dtype
        )
        if (
            not isinstance(out, torch.Tensor)
            or out.dtype != dtype
            or out.device != x.device
            or out.shape != (flat.shape[0], self.shape[0])
        ):
            raise ValueError("Invalid Nano W8A16 projection output")
        return out.reshape(*x.shape[:-1], self.shape[0])

    def apply_gdp_pair(self, layer, x, decay):
        """MX8 wqkv_gate and BF16 decay/beta in one launch with one row order."""
        if not self.processed or x.dtype != torch.bfloat16 or x.ndim != 2:
            raise ValueError("Invalid Nano GDP pair dispatch")
        return torch.ops.vllm.ml5_mx8_gdp_input(
            x.contiguous(), layer.weight, layer.weight_scale, decay
        )


class PackedHead(PackedLinear):
    supports_lm_head = True
    fp32_logits = True


class PackedConfig(OnlineQuantizationConfig):
    description: str

    def __init__(self, args, gpu, tp, draft, project, subset=None):
        super().__init__(args)
        self.gpu = gpu
        self.tp = tp
        self.draft = draft
        self.project = project
        self.expected = plan(MX8, gpu, tp, subset)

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
        method.gdp_pair = self.gpu == "gfx950" and prefix != HEAD
        return method

    def shard(self, name):
        return ((262144 if name == HEAD else 18432) // self.tp, 3072)

    def audit(self, model):
        actual = {
            "language_model." + path: mod
            for path, mod in model.named_modules(remove_duplicate=False)
            if isinstance(getattr(mod, "quant_method", None), PackedLinear)
        }
        if actual.keys() != self.expected.keys():
            raise ValueError("Packed Nano targets differ from the plan")
        total = 0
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
            stage = getattr(method, "draft_source", None)
            if self.draft and name == HEAD:
                if (
                    stage is None
                    or stage.dtype != torch.bfloat16
                    or stage.shape != (n, k)
                    or stage.device != layer.weight.device
                ):
                    raise ValueError("Missing original proposal shard")
            elif stage is not None:
                raise ValueError("Unexpected BF16 staging")
        init_logger(__name__).warning(
            "%s | W8A16=%s packed_bytes=%d proposal_staged=%s",
            self.description,
            BACKEND,
            total,
            self.draft,
        )
        return total
