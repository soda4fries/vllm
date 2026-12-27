# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed ML5 Mixed v1 on gfx1151/gfx1201 (experimental, unqualified).

Head: packed MXFP8 with FP32 logits (rdna_mx8_exact). Dense FFN W1/W2:
packed MXFP4 from the released MXFP8 reconstruction, run by rdna_mx4_dense
with W1's ReLU^2 fused. GDP inputs: packed MXFP4 from the BF16 checkpoint, run
by rdna_mx4_exact; on gfx1151 at M1-5 the BF16 decay/beta rows run in the same
launch (wvSplitK order), otherwise on the released BF16 dispatch.
"""

import torch
import torch.nn.functional as F

from vllm import envs
from vllm.logger import init_logger

# Import the custom op when Mixed is selected, independent of the registry flag.
from vllm.model_executor.kernels.linear.mxfp4 import rdna_w4a16  # noqa: F401
from vllm.model_executor.layers.quantization.online.fp8 import OnlineLinearBase
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
    dequantize_mxfp4_e8m0,
    downcast_to_mxfp,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    dequant_mxfp8_to_bf16,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp4Static,
    kMxfp8Static,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.utils import replace_parameter
from vllm.utils.torch_utils import direct_register_custom_op

from .dense_mx8 import PackedConfig, PackedHead
from .dense_policy import HEAD, MX4, plan

BACKEND = "rdna_mx8_exact(head) + rdna_mx4_dense(W1/W2) + rdna_mx4_exact(GDP)"
_SEEN: set = set()


def _rdna_mx8(
    x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, fp32: bool
) -> torch.Tensor:
    from vllm.model_executor.kernels.linear.mxfp8 import rdna_mx8_exact

    y = rdna_mx8_exact.rdna_mx8_linear(x, w, s, head=fp32)
    if y is None:
        # Widths without a released-order kernel: exact BF16 rows, FP32 out.
        dtype = torch.float32 if fp32 else torch.bfloat16
        y = x.new_empty((x.shape[0], w.shape[0]), dtype=dtype)
        for a in range(0, w.shape[0], 16384):
            deq = dequant_mxfp8_to_bf16(w[a : a + 16384], s[a : a + 16384])
            y[:, a : a + 16384] = torch.mm(x, deq.t(), out_dtype=dtype)
    if (w.shape[0], y.dtype) not in _SEEN:
        _SEEN.add((w.shape[0], y.dtype))
        init_logger(__name__).info("Nano Mixed MX8 dispatch N=%d M=%d", *y.shape[::-1])
    return y


def _rdna_mx8_fake(
    x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, fp32: bool
) -> torch.Tensor:
    dtype = torch.float32 if fp32 else torch.bfloat16
    return x.new_empty((x.shape[0], w.shape[0]), dtype=dtype)


def rdna_projection():
    if not hasattr(torch.ops.vllm, "ml5_rdna_mx8_w8a16"):
        direct_register_custom_op(
            "ml5_rdna_mx8_w8a16", _rdna_mx8, fake_impl=_rdna_mx8_fake
        )

    def project(x, w, s, *, arch, out_dtype):
        if arch not in ("gfx1151", "gfx1201"):
            raise ValueError("RDNA MX8 kernel on another architecture")
        return torch.ops.vllm.ml5_rdna_mx8_w8a16(
            x.contiguous(), w, s, out_dtype == torch.float32
        )

    return project


@torch.no_grad()
def pack_mx4(source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 [N, K] -> canonical MXFP4 [N, K/2] codes and [N, K/32] E8M0."""
    from vllm.model_executor.kernels.linear.mxfp8.rdna_mx4_dense import (
        expand_mx4,
        scales_exact,
    )

    n, k = source.shape
    w = torch.empty((n, k // 2), dtype=torch.uint8, device=source.device)
    s = torch.empty((n, k // 32), dtype=torch.uint8, device=source.device)
    for a in range(0, n, 2048):
        q, sc, _ = downcast_to_mxfp(source[a : a + 2048].contiguous(), axis=-1)
        w[a : a + 2048].copy_(q.view(torch.uint8))
        s[a : a + 2048].copy_(sc.view(torch.uint8))
    head = slice(0, min(n, 256))
    ref = dequantize_mxfp4_e8m0(w[head], s[head], torch.bfloat16)
    if not scales_exact(w, s) or not torch.equal(
        expand_mx4(w[head].contiguous(), s[head].contiguous()).view(torch.int16),
        ref.view(torch.int16),
    ):
        raise ValueError("MXFP4 pack is outside the exact RDNA decode contract")
    return w, s


class PackedMx4Dense(OnlineLinearBase):
    """Dense FFN W1/W2: packed MXFP4, BF16 activations, released MX8 order."""

    accepts_activation_override = True
    activation_quant_key = None
    fuses_relu2 = True
    processed = False
    wide = False

    def __init__(self, activation_quant_key=None):
        super().__init__()
        if activation_quant_key is not None:
            raise ValueError("Nano Mixed RDNA dense FFN requires BF16 activation")

    @property
    def kernel(self):
        return self  # ClampedReLU2FeedForward fuses ReLU^2 through apply_weights

    def process_weights_after_loading(self, layer):
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        if self.processed:
            raise ValueError("Nano packed Mixed supports cold starts only")
        bias = getattr(layer, "bias", None)
        if self.requantization_source is None or bias is not None:
            raise ValueError("Nano dense FFN must convert from its released MXFP8")
        source = self.get_weight_for_quantization(layer)
        if source.dtype != torch.bfloat16 or source.ndim != 2 or source.is_meta:
            raise ValueError("Expected the materialized BF16 MXFP8 reconstruction")
        w, s = pack_mx4(source)
        replace_parameter(layer, "weight", w)
        replace_parameter(layer, "weight_scale", s)
        self.release_requantization_source_weights(layer)
        layer.input_scale = None
        layer._rdna_mx4_dense = True
        layer._already_called_process_weights_after_loading = True
        self.processed = True

    def apply_weights(self, layer, x, bias=None, relu2_clamp: float = 0.0):
        if not self.processed or bias is not None or x.dtype != torch.bfloat16:
            raise ValueError("Invalid Nano Mixed dense dispatch")
        if self.wide:
            return torch.ops.vllm.ml5_rdna_mx4_dense_wide(
                x, layer.weight, layer.weight_scale, float(relu2_clamp)
            )
        return torch.ops.vllm.rdna_mx4_w4a16(
            x, layer.weight, layer.weight_scale, float(relu2_clamp)
        )

    def apply(self, layer, x, bias=None):
        return self.apply_weights(layer, x, bias)


def _gdp(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    from vllm.model_executor.kernels.linear.mxfp4 import rdna_mx4_exact

    x2 = x.reshape(-1, x.shape[-1])
    y = rdna_mx4_exact.rdna_mx4_linear(x2, w, s)
    if y is None:  # not reached for the Nano GDP shapes
        from vllm.model_executor.kernels.linear.mxfp8.rdna_mx4_dense import (
            expand_mx4,
        )

        y = F.linear(x2, expand_mx4(w, s))
    return y.view(*x.shape[:-1], w.shape[0])


def _gdp_fake(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], w.shape[0]))


def _gdp_pair(
    x: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    db: torch.Tensor,
    db_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.model_executor.kernels.linear.mxfp4 import rdna_mx4_exact
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    x2 = x.reshape(-1, x.shape[-1])
    pair = rdna_mx4_exact.rdna_mx4_gdp_fused_1151(x2, w, s, db)
    if pair is None:
        pair = _gdp(x2, w, s), rocm_unquantized_gemm_impl(x2, db_weight, None)
    lead = x.shape[:-1]
    return pair[0].view(*lead, w.shape[0]), pair[1].view(*lead, db.shape[0])


def _gdp_pair_fake(
    x: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    db: torch.Tensor,
    db_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    lead = x.shape[:-1]
    return x.new_empty((*lead, w.shape[0])), x.new_empty((*lead, db.shape[0]))


def mx4_wide_cache_layers(opts: dict) -> int | None:
    """Resolve once at load. None keeps Mixed unchanged, zero uses scratch."""
    if opts["gpu"] != "gfx1151":
        return None
    enabled = opts.get("mx4_wide", False)
    layers = opts.get("mx4_wide_cache_layers", 0)
    if envs.is_set("VLLM_ROCM_ML5_MX4_WIDE"):
        enabled = envs.VLLM_ROCM_ML5_MX4_WIDE
    if envs.is_set("VLLM_ROCM_ML5_MX4_WIDE_CACHE_LAYERS"):
        layers = envs.VLLM_ROCM_ML5_MX4_WIDE_CACHE_LAYERS
    if type(enabled) is not bool or type(layers) is not int:
        raise ValueError("Expected an MXFP4 wide boolean and integer cache size")
    return layers if enabled else None


def _gdp_pair_wide(
    x: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    db: torch.Tensor,
    db_weight: torch.Tensor,
    panel: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.model_executor.kernels.linear.mxfp4 import rdna_mx4_wide
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    y = rdna_mx4_wide.gdp_wide(x2, w, s, panel)
    if y is None:
        return _gdp_pair(x, w, s, db, db_weight)
    lead = x.shape[:-1]
    y2 = rocm_unquantized_gemm_impl(x2, db_weight, None)
    return y.view(*lead, w.shape[0]), y2.view(*lead, db.shape[0])


def _gdp_pair_wide_fake(x, w, s, db, db_weight, panel=None):
    return _gdp_pair_fake(x, w, s, db, db_weight)


def _gdp_wide(
    x: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    panel: torch.Tensor | None = None,
) -> torch.Tensor:
    from vllm.model_executor.kernels.linear.mxfp4 import rdna_mx4_wide

    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    y = rdna_mx4_wide.gdp_wide(x2, w, s, panel)
    if y is None:
        return _gdp(x, w, s)
    return y.view(*x.shape[:-1], w.shape[0])


def _gdp_wide_fake(x, w, s, panel=None):
    return _gdp_fake(x, w, s)


def _dense_wide(
    x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, relu2_clamp: float
) -> torch.Tensor:
    from vllm.model_executor.kernels.linear.mxfp4 import rdna_mx4_wide

    y = rdna_mx4_wide.dense_wide(x.reshape(-1, x.shape[-1]), w, s, relu2_clamp)
    if y is None:
        return torch.ops.vllm.rdna_mx4_w4a16(x, w, s, relu2_clamp)
    return y.view(*x.shape[:-1], w.shape[0])


def _dense_wide_fake(x, w, s, relu2_clamp):
    return x.new_empty((*x.shape[:-1], w.shape[0]))


for _name, _impl, _fake in (
    ("ml5_rdna_mx4_gdp", _gdp, _gdp_fake),
    ("ml5_rdna_mx4_gdp_pair", _gdp_pair, _gdp_pair_fake),
    ("ml5_rdna_mx4_gdp_wide", _gdp_wide, _gdp_wide_fake),
    ("ml5_rdna_mx4_gdp_pair_wide", _gdp_pair_wide, _gdp_pair_wide_fake),
    ("ml5_rdna_mx4_dense_wide", _dense_wide, _dense_wide_fake),
):
    if not hasattr(torch.ops.vllm, _name):
        direct_register_custom_op(_name, _impl, fake_impl=_fake)


class PackedMx4Gdp(OnlineLinearBase):
    """GDP input: packed MXFP4 from the BF16 checkpoint, released order.

    The uint8 weight is not a BF16 linear, so lossless packing never sees it.
    """

    accepts_activation_override = True
    activation_quant_key = None
    processed = False
    wide = False

    def __init__(self, activation_quant_key=None):
        super().__init__()
        if activation_quant_key is not None:
            raise ValueError("Nano Mixed RDNA GDP input requires BF16 activation")

    def process_weights_after_loading(self, layer):
        from vllm.model_executor.kernels.linear.mxfp4.rdna_mx4_exact import (
            scales_exact,
        )

        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        if self.processed:
            raise ValueError("Nano packed Mixed supports cold starts only")
        bias = getattr(layer, "bias", None)
        if self.requantization_source is not None or bias is not None:
            raise ValueError("Nano GDP input must convert from its BF16 checkpoint")
        source = self.get_weight_for_quantization(layer)
        if source.dtype != torch.bfloat16 or source.ndim != 2 or source.is_meta:
            raise ValueError("Expected the materialized BF16 GDP input")
        w, s = pack_mx4(source)
        if not scales_exact(w, s):
            raise ValueError("GDP MXFP4 scales outside the exact GDP-kernel range")
        replace_parameter(layer, "weight", w)
        replace_parameter(layer, "weight_scale", s)
        layer.input_scale = None
        layer._already_called_process_weights_after_loading = True
        self.processed = True

    def apply(self, layer, x, bias=None):
        if not self.processed or bias is not None or x.dtype != torch.bfloat16:
            raise ValueError("Invalid Nano Mixed GDP dispatch")
        if self.wide:
            return torch.ops.vllm.ml5_rdna_mx4_gdp_wide(
                x, layer.weight, layer.weight_scale, getattr(layer, "_mx4_panel", None)
            )
        return torch.ops.vllm.ml5_rdna_mx4_gdp(x, layer.weight, layer.weight_scale)

    def apply_with_decay(self, layer, x, decay):
        """GDP input and the BF16 decay/beta rows together (same launch at M1-5)."""
        if not self.processed or x.dtype != torch.bfloat16:
            raise ValueError("Invalid Nano Mixed GDP dispatch")
        db = getattr(layer, "_mx4_decay_beta", None)
        if self.wide:
            return torch.ops.vllm.ml5_rdna_mx4_gdp_pair_wide(
                x,
                layer.weight,
                layer.weight_scale,
                decay.weight if db is None else db,
                decay.weight,
                getattr(layer, "_mx4_panel", None),
            )
        return torch.ops.vllm.ml5_rdna_mx4_gdp_pair(
            x,
            layer.weight,
            layer.weight_scale,
            decay.weight if db is None else db,
            decay.weight,
        )


def _r9700_head():
    """gfx1201 TP2: the r97c1 head (compact MTP3 proposal staging, validated
    INT4 copy) with the Mixed head's projection."""
    from .gfx1201_mx8 import PackedHead as R9700Head

    return R9700Head


class MixedConfig(PackedConfig):
    def __init__(self, args, gpu, tp, draft, project, cache_layers=None):
        super().__init__(args, gpu, tp, draft, project, cache_layers=cache_layers)
        self.expected = plan(MX4, gpu, tp)
        if gpu == "gfx1201" and tp != 2:
            raise ValueError("R9700 Mixed requires TP2")
        self.head_cls = _r9700_head() if gpu == "gfx1201" else PackedHead

    def _get_method_cls(self, spec, table, layer_cls):
        if (
            spec is None
            or "activation" not in spec.fields_set
            or spec.activation is not None
            or spec.hadamard_size is not None
        ):
            raise ValueError("Use explicit null activation and no rotation")
        if spec.weight == kMxfp8Static and issubclass(layer_cls, ParallelLMHead):
            return self.head_cls
        if spec.weight == kMxfp4Static:
            return PackedMx4Gdp  # dense FFN methods are swapped in below
        raise ValueError(f"Unsupported Nano Mixed quantization {spec}")

    def get_quant_method(self, layer, prefix):
        method = super(PackedConfig, self).get_quant_method(layer, prefix)
        if method is None or prefix not in self.expected:
            if method is not None:
                raise ValueError(f"Unexpected Mixed target {prefix}")
            return None
        if prefix == HEAD:
            if not isinstance(method, PackedHead):
                raise ValueError("Mixed requires a packed MX8 target head")
            method.gpu = self.gpu
            method.project = self.project
            method.stage_head = self.draft
            method.shape = self.shard(prefix)
        else:
            if prefix.endswith((".mlp.w1", ".mlp.w2")):
                method = PackedMx4Dense()
            elif not isinstance(method, PackedMx4Gdp):
                raise ValueError("Mixed requires a packed MX4 GDP input")
            method.wide = self.cache_layers is not None
        return method

    def expected_method(self, name):
        if name == HEAD:
            return self.head_cls
        return PackedMx4Dense if name.endswith((".w1", ".w2")) else PackedMx4Gdp

    def shard(self, name):
        tp = self.tp
        if name == HEAD:
            return (262144 // tp, 3072)
        if name.endswith(".w1"):
            return (12288 // tp, 3072)
        if name.endswith(".w2"):
            return (3072, 12288 // tp)
        return (18432 // tp, 3072)

    def audit(self, model):
        total, extra, counts = 0, 0, {"head": 0, "dense": 0, "gdp": 0}
        cache = self.cache_layers or 0
        cached, warm = 0, []
        for name in self.expected:
            layer = model.get_submodule(name.removeprefix("language_model."))
            n, k = self.shard(name)
            if name == HEAD:
                m = layer.quant_method
                if not (isinstance(m, PackedHead) and m.processed):
                    raise ValueError("Mixed head is not packed MXFP8")
                if (getattr(m, "draft_source", None) is not None) != self.draft:
                    raise ValueError("Mixed proposal staging mismatch")
                from vllm.model_executor.kernels.linear.mxfp8 import rdna_mx8_exact

                if not rdna_mx8_exact.scales_exact(layer.weight, layer.weight_scale):
                    raise ValueError("Mixed head scales outside the exact MX8 range")
                shapes = (((n, k), torch.float8_e4m3fn), ((n, k // 32), torch.uint8))
                counts["head"] += 1
            elif name.endswith((".w1", ".w2")):
                if not (
                    isinstance(layer.quant_method, PackedMx4Dense)
                    and layer.quant_method.processed
                ):
                    raise ValueError(f"Mixed dense FFN is not packed: {name}")
                shapes = (((n, k // 2), torch.uint8), ((n, k // 32), torch.uint8))
                counts["dense"] += 1
                warm.append(layer)
            else:
                if not (
                    isinstance(layer.quant_method, PackedMx4Gdp)
                    and layer.quant_method.processed
                ):
                    raise ValueError(f"Mixed GDP input is not packed: {name}")
                # The fused M1-5 kernel reads canonical rows; gfx11 pads the
                # released BF16 decay/beta rows, so keep a contiguous copy.
                path = name.removeprefix("language_model.")
                if self.gpu == "gfx1151":  # gfx1201 has no fused pair kernel
                    decay = model.get_submodule(
                        path.replace("wqkv_gate", "w_decay_beta")
                    )
                    dw = decay.weight
                    copy = dw if dw.is_contiguous() else dw.contiguous()
                    layer._mx4_decay_beta = copy
                    if copy is not dw:
                        extra += copy.numel() * 2
                shapes = (((n, k // 2), torch.uint8), ((n, k // 32), torch.uint8))
                counts["gdp"] += 1
                warm.append(layer)
            for param, (shape, dtype) in zip(
                (layer.weight, layer.weight_scale), shapes, strict=True
            ):
                if param.dtype != dtype or tuple(param.shape) != shape:
                    raise ValueError(f"Invalid packed Mixed storage: {name}")
                total += param.numel()
            if (
                cached < cache
                and isinstance(layer.quant_method, PackedMx4Gdp)
                and layer.weight.is_cuda
            ):
                from vllm.model_executor.kernels.linear.mxfp4 import rdna_mx4_wide

                panel = torch.empty(
                    (n, k), device=layer.weight.device, dtype=torch.bfloat16
                )
                rdna_mx4_wide.expand_panel(layer.weight, layer.weight_scale, panel)
                layer.register_buffer("_mx4_panel", panel, persistent=False)
                cached += 1
        if counts != {"head": 1, "dense": 8, "gdp": 32}:
            raise ValueError(f"Unexpected Mixed target counts {counts}")
        if self.gpu == "gfx1151" and envs.VLLM_ROCM_ML5_MIXED_MAX != "off":
            from .dense_max import install

            install(model)
        if self.cache_layers is not None and warm[0].weight.is_cuda:
            _warm_wide(warm)
            init_logger(__name__).info("Strix MXFP4 wide, cached GDP panels=%d", cached)
        init_logger(__name__).warning(
            "%s | %s packed_bytes=%d decay_beta_copy_bytes=%d proposal_staged=%s",
            self.description,
            BACKEND,
            total,
            extra,
            self.draft,
        )
        return total


def _warm_wide(layers) -> None:
    """Compile every M >= 2048 kernel (full and partial last tile) at load."""
    seen = set()
    for layer in layers:
        method = layer.quant_method
        k = 2 * layer.weight.shape[1]
        key = (type(method), tuple(layer.weight.shape), hasattr(layer, "_mx4_panel"))
        if key in seen:
            continue
        seen.add(key)
        # W1 with ReLU^2 has its own kernels, and its FlyDSL GEMM starts at 4096.
        fused = envs.VLLM_ROCM_ML5_MX4_FUSED_RELU2 and layer.weight.shape[0] == 12288
        for m in (2048, 2049, 4096, 4097) if fused else (2048, 2049):
            x = torch.zeros((m, k), device=layer.weight.device, dtype=torch.bfloat16)
            if isinstance(method, PackedMx4Dense):
                method.apply_weights(layer, x, relu2_clamp=16.0 if fused else 0.0)
            else:
                method.apply(layer, x)
    torch.accelerator.synchronize()


def mixed_config(args, opts, tp, draft):
    gpu = opts["gpu"]
    if gpu not in ("gfx1151", "gfx1201"):
        raise NotImplementedError("Packed Mixed is wired for RDNA only")
    return MixedConfig(
        args, gpu, tp, draft, rdna_projection(), mx4_wide_cache_layers(opts)
    )
