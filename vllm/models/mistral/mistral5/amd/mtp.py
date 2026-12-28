# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-native sequential MTP drafter (`Mistral5MTP`) for Mistral 5."""

import copy
from collections.abc import Iterable
from typing import ClassVar, cast

import regex as re
import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm import ir
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.config.quantization import QuantSpec
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.quantization.online.lm_head import (
    lm_head_padding_size,
    lm_head_quant_config,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    DEFAULT_VOCAB_PADDING_SIZE,
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModalEmbeddings,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    _merge_multimodal_embeddings,
    get_draft_quant_config,
    maybe_prefix,
)
from vllm.models.mistral.mistral5.amd import (
    draft_vocab_gfx1201,
    mtp_exact_rdna,
)
from vllm.models.mistral.mistral5.amd import tp2_comm_gfx1201 as tp2_comm
from vllm.models.mistral.mistral5.amd.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral5.amd.model import (
    _map_mistral5_layer_subname,
    prepare_mistral5_weights,
)
from vllm.models.mistral.mistral5.amd.moe import MistralLatentMoE
from vllm.models.mistral.mistral5.amd.mxfp4_routed_experts import (
    check_packed_expert_load,
)
from vllm.models.mistral.mistral5.amd.packed_bf16_gfx1151 import use_packed_bf16_gemms
from vllm.models.mistral.mistral5.amd.sparse_mqa import (
    MistralSparseMQAAttention,
    SparseMQAMetadata,
)
from vllm.platforms import current_platform

_MTP_LAYER_WEIGHT = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")


def _on_rdna() -> bool:
    """gfx1151 and gfx1201 run the draft eagerly with exact fused kernels."""
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx1151, on_gfx1201

    return on_gfx1151() or on_gfx1201()


def map_mistral5_mtp_weight_name(
    raw_name: str,
    layer_offset: int,
    *,
    latent_moe_shortcut: bool,
) -> str | None:
    """Map a consolidated `mtp_*` checkpoint weight to `Mistral5MTP`."""
    if not raw_name.startswith("mtp_"):
        return None
    if ".shortcut_moe_" in raw_name and not latent_moe_shortcut:
        raise ValueError(
            f"The MTP head has {raw_name}: it was trained with shortcut MoE, "
            "but params.json does not set mtp.shortcut_moe: true."
        )
    if raw_name.startswith("mtp_linear."):
        return "model.eagle_linear." + raw_name.removeprefix("mtp_linear.")
    if raw_name.startswith("mtp_norm."):
        return "model.norm." + raw_name.removeprefix("mtp_norm.")
    if raw_name.startswith("mtp_norm_e."):
        return "model.norm_e." + raw_name.removeprefix("mtp_norm_e.")
    if raw_name.startswith("mtp_norm_h."):
        return "model.norm_h." + raw_name.removeprefix("mtp_norm_h.")
    match = _MTP_LAYER_WEIGHT.match(raw_name)
    if match is None:
        return None
    layer_idx = layer_offset + int(match.group(1))
    subname = _map_mistral5_layer_subname(match.group(2))
    return f"model.layers.{layer_idx}.{subname}"


def _shard_eagle_inputs(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    tp_rank: int,
    tp_size: int,
) -> torch.Tensor:
    """Slice `[inputs_embeds, hidden_states]` for this TP rank without a full cat."""
    hidden_size = inputs_embeds.shape[-1]
    total_size = 2 * hidden_size
    assert total_size % tp_size == 0, f"{total_size=} not divisible by {tp_size=}"
    shard_size = total_size // tp_size
    start = tp_rank * shard_size
    end = start + shard_size
    if end <= hidden_size:
        return inputs_embeds[..., start:end]
    if start >= hidden_size:
        return hidden_states[..., start - hidden_size : end - hidden_size]
    return torch.cat(
        (inputs_embeds[..., start:], hidden_states[..., : end - hidden_size]), dim=-1
    )


class Mistral5MTPInputProjection(RowParallelLinear):
    """Project `[inputs_embeds, hidden_states]` -> `hidden_size`."""

    def forward(  # ty: ignore[incompatible-method-override]
        self, inputs_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        if self.input_is_parallel:
            proj_in = _shard_eagle_inputs(
                inputs_embeds, hidden_states, self.tp_rank, self.tp_size
            )
        else:
            proj_in = torch.cat((inputs_embeds, hidden_states), dim=-1)
        out, _ = super().forward(proj_in)
        return out


class Mistral5MTPDecoderLayer(nn.Module):
    """Single-residual-stream SparseMQA + MoE/dense decoder block for ML5 MTP."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        is_moe: bool,
        topk_indices_buffer: torch.Tensor,
        prefix: str,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        # Out-of-place add + RMSNorm for the shortcut path.
        self.add_norm = ir.ops.fused_add_rms_norm
        if getattr(config, "index_topk", None) is None:
            raise ValueError("Mistral5MTP requires mtp.dsa with index_topk configured")
        self.self_attn = MistralSparseMQAAttention(
            vllm_config=vllm_config,
            config=config,
            has_indexer=True,
            topk_indices_buffer=topk_indices_buffer,
            prefix=f"{prefix}.self_attn",
        )
        self.has_shortcut = bool(getattr(config, "latent_moe_shortcut", False))
        self.mlp: MistralLatentMoE | ClampedReLU2FeedForward
        if is_moe:
            self.mlp = MistralLatentMoE(
                vllm_config=vllm_config,
                config=config,
                prefix=f"{prefix}.mlp",
                has_shortcut=self.has_shortcut,
                uses_wide_residual=False,
            )
        else:
            self.mlp = ClampedReLU2FeedForward(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                clamp_scale=config.activation_tanh_clamp_scale,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.mlp",
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        rows: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`rows` keeps only those tokens after attention (see query_rows)."""
        if residual is None:
            residual = hidden_states
            normed_attn = self.input_layernorm(hidden_states)
        else:
            normed_attn, residual = self.input_layernorm(hidden_states, residual)

        attn_out = self.self_attn(normed_attn, query_rows=rows)
        if rows is not None:
            residual = residual.index_select(0, rows)
        shortcut_in = residual if self.has_shortcut else None
        if shortcut_in is None:
            normed_ffn, residual = self.post_attention_layernorm(attn_out, residual)
        else:
            # The latent shortcut consumes the pre-attention residual. The
            # normal RMSNorm call donates its residual to the fused add op.
            norm = self.post_attention_layernorm
            normed_ffn, residual = self.add_norm(
                attn_out, residual, norm.weight.data, norm.variance_epsilon
            )

        if isinstance(self.mlp, MistralLatentMoE):
            if self.has_shortcut:
                assert shortcut_in is not None and self.mlp.shortcut_norm is not None
                routed_in = self.mlp.shortcut_norm(shortcut_in)
            else:
                routed_in = normed_ffn
            routed_out, shared_out = self.mlp(normed_ffn, routed_in, routed_in)
            ffn_out = routed_out + shared_out
        else:
            ffn_out = self.mlp(normed_ffn)
        return ffn_out, residual


@support_torch_compile(
    dynamic_arg_dims={
        "hidden_states": 0,
        "inputs_embeds": 0,
    },
    enable_if=lambda vllm_config: not _on_rdna(),
)
class Mistral5MTPModel(nn.Module):
    """Inner model container for `Mistral5MTP` (shares target embeds/buffer)."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        layer_offset: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_offset = layer_offset
        hidden_size = config.hidden_size

        # Placeholder replaced by `load_eagle_model` with the target's embeddings.
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )

        norm_strategy = getattr(config, "mtp_norm_strategy", "eagle")
        self.norm_e: RMSNorm | None = None
        self.norm_h: RMSNorm | None = None
        if norm_strategy == "megatron":
            self.norm_e = RMSNorm(hidden_size, eps=config.rms_norm_eps)
            self.norm_h = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        elif norm_strategy != "eagle":
            raise ValueError(f"Unsupported ML5 MTP norm_strategy={norm_strategy!r}")

        self.eagle_linear = Mistral5MTPInputProjection(
            hidden_size * 2,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "eagle_linear"),
        )

        topk = getattr(config, "index_topk", None)
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.topk_indices_buffer = torch.empty(
            max_tokens,
            topk if topk is not None else 1,
            dtype=torch.int32,
            device=current_platform.device_type,
        )

        ffn_types = getattr(
            config, "ffn_layer_types", ["moe"] * config.num_hidden_layers
        )
        self.layers = nn.ModuleDict(
            {
                str(layer_offset + i): Mistral5MTPDecoderLayer(
                    vllm_config=vllm_config,
                    config=config,
                    is_moe=(ffn_types[i] == "moe"),
                    topk_indices_buffer=self.topk_indices_buffer,
                    prefix=maybe_prefix(prefix, f"layers.{layer_offset + i}"),
                )
                for i in range(config.num_hidden_layers)
            }
        )
        self.norm = RMSNorm(hidden_size, eps=config.rms_norm_eps)

        # A draft prefill only samples each request's last token, so a
        # one-layer draft attends and runs its MLP for those rows alone. On
        # gfx1201 the exact norms keep the full batch's reduction order and
        # the other kernels round a row the same way at any row count, up to
        # the decode kernels' 48 rows.
        self.prefill_rows: torch.Tensor | None = None
        self.max_select_tokens: int | None = None
        parallel = vllm_config.parallel_config
        if (
            config.num_hidden_layers == 1
            and parallel.prefill_context_parallel_size == 1
            and not vllm_config.lora_config
            and current_platform.is_rocm()
        ):
            from vllm.platforms.rocm import on_gfx1151, on_gfx1201

            if on_gfx1151() and parallel.tensor_parallel_size == 1:
                self.max_select_tokens = max_tokens
            elif on_gfx1201() and parallel.tensor_parallel_size == 2:
                self.max_select_tokens = 48

    def set_prefill_rows(self, rows: torch.Tensor) -> None:
        """The speculator's [max_num_reqs] last-token rows of a draft prefill."""
        if self.max_select_tokens is not None:
            self.prefill_rows = rows
            self.layers[str(self.layer_offset)].self_attn.attn.query_rows = rows

    def _query_rows(self, tokens: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """(selected rows, token_to_req) when only the last rows are sampled."""
        if self.prefill_rows is None or tokens > cast(int, self.max_select_tokens):
            return None
        metadata = get_forward_context().attn_metadata
        attn = self.layers[str(self.layer_offset)].self_attn.attn
        if not isinstance(metadata, dict) or attn.layer_name not in metadata:
            return None
        md = cast(SparseMQAMetadata, metadata[attn.layer_name])
        n = md.num_reqs
        if 0 < n < tokens == md.num_actual_tokens and n <= self.prefill_rows.numel():
            return self.prefill_rows[:n], md.token_to_req[:tokens]
        return None

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor,
    ) -> torch.Tensor:
        if self.norm_e is not None:
            assert self.norm_h is not None
            inputs_embeds = self.norm_e(inputs_embeds)
            hidden_states = self.norm_h(hidden_states)

        x = self.eagle_linear(inputs_embeds, hidden_states)
        selection = self._query_rows(x.shape[0])
        rows = selection[0] if selection is not None else None
        residual: torch.Tensor | None = None
        with mtp_exact_rdna.batch_rows(x.shape[0] if rows is not None else None):
            for i in range(self.config.num_hidden_layers):
                layer = self.layers[str(self.layer_offset + i)]
                x, residual = layer(x, residual, rows)
            if residual is not None:
                x, _ = self.norm(x, residual)
            else:
                x = self.norm(x)
        if selection is not None:
            # Every token of a request gets its request's row; only the last
            # one is sampled. Padding can repeat request zero.
            return x.index_select(0, selection[1].clamp(0, x.shape[0] - 1))
        return x


class Mistral5MTP(nn.Module, SupportsMultiModalEmbeddings):
    """vLLM-native sequential MTP drafter for ML5 Nano and Flash."""

    has_own_embed_tokens = False
    has_own_lm_head = False
    quantizes_own_lm_head = False

    packed_modules_mapping: ClassVar[dict[str, list[str]]] = {
        "qkv_proj": ["wq", "wk", "wv"],
        "wk_weights_proj": ["wk", "weights_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None, "ML5 MTP requires a speculative config"
        assert speculative_config.draft_model_config is not None, (
            "ML5 MTP requires a draft model config"
        )

        target_model_config = vllm_config.model_config
        target_quant_config = vllm_config.quant_config
        layer_offset = target_model_config.get_total_num_hidden_layers()

        draft_model_config = copy.copy(speculative_config.draft_model_config)
        draft_hf_config = draft_model_config.hf_config.get_text_config()
        draft_model_config.hf_config = draft_hf_config
        draft_model_config.hf_text_config = draft_hf_config
        # Draft prefill shares the target's SparseMQA metadata and indexer
        # prefill workspaces, so size them from the target's max_model_len.
        draft_model_config.max_model_len = target_model_config.max_model_len

        draft_quant_config = get_draft_quant_config(vllm_config)
        if draft_quant_config is not None:
            configure_quant_config(draft_quant_config, type(self))

        self.config = draft_hf_config
        self.quant_config = draft_quant_config
        self.layer_offset = layer_offset

        vllm_config.model_config = draft_model_config
        vllm_config.quant_config = draft_quant_config
        try:
            self.model = Mistral5MTPModel(
                vllm_config=vllm_config,
                config=draft_hf_config,
                layer_offset=layer_offset,
                prefix=maybe_prefix(prefix, "model"),
            )
        finally:
            vllm_config.model_config = target_model_config
            vllm_config.quant_config = target_quant_config
        use_packed_bf16_gemms(vllm_config, self.model)
        if _on_rdna():
            mtp_exact_rdna.install(self.model)
            for layer in self.model.layers.values():
                layer.add_norm = mtp_exact_rdna.add_norm

        cudagraph_mode = vllm_config.compilation_config.cudagraph_mode
        if cudagraph_mode is not None and cudagraph_mode.has_piecewise_cudagraphs():
            # Piecewise graph replay reads the embedding from its capture address.
            self._draft_embeds = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                draft_hf_config.hidden_size,
                dtype=target_model_config.dtype,
                device=current_platform.device_type,
            )
        else:
            self._draft_embeds = None

        # On gfx1201 at TP2, a quantized draft head keeps only the rows of the
        # proposal vocabulary (see draft_vocab_gfx1201); it is loaded from the
        # checkpoint's lm_head instead of copied from the target.
        self.draft_vocab_ids: torch.Tensor | None = None
        quantization = speculative_config.draft_lm_head_quantization
        head_size = draft_hf_config.vocab_size
        if (
            quantization is not None
            and current_platform.is_rocm()
            and vllm_config.parallel_config.tensor_parallel_size == 2
            and not vllm_config.lora_config
            and not draft_hf_config.tie_word_embeddings
        ):
            from vllm.platforms.rocm import on_gfx1201

            if on_gfx1201():
                ids = draft_vocab_gfx1201.load_draft_vocab(
                    draft_vocab_gfx1201.VOCAB_PATH, draft_hf_config.vocab_size
                )
                self.draft_vocab_ids = ids.to(current_platform.device_type)
                head_size = ids.numel()
                self.has_own_lm_head = self.quantizes_own_lm_head = True
        # Otherwise an unquantized placeholder that `load_eagle_model` replaces
        # with the target lm_head or its quantized copy.
        self.lm_head = ParallelLMHead(
            head_size,
            draft_hf_config.hidden_size,
            padding_size=lm_head_padding_size(2)
            if self.draft_vocab_ids is not None
            else DEFAULT_VOCAB_PADDING_SIZE,
            quant_config=None
            if self.draft_vocab_ids is None
            else lm_head_quant_config(cast(QuantSpec, quantization)),
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = tp2_comm.logits_processor_cls(vllm_config)(
            head_size,
            soft_cap=getattr(draft_hf_config, "softmax_tanh_gating", None),
        )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
        handle_oov_mm_token: bool = False,
    ) -> torch.Tensor:
        inputs_embeds = self.model.embed_input_ids(input_ids)
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        assert is_multimodal is not None
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            # Keep the embedding all-reduce outside the compiled model: some TP
            # ranks don't consume the embeddings in the input projection.
            inputs_embeds = self.embed_input_ids(input_ids)
            if self._draft_embeds is not None:
                embeds = self._draft_embeds[: inputs_embeds.shape[0]]
                embeds.copy_(inputs_embeds)
                inputs_embeds = embeds
        return self.model(hidden_states, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        if logits is None or self.draft_vocab_ids is None:
            return logits
        return draft_vocab_gfx1201.expand_draft_logits(
            logits, self.draft_vocab_ids, self.config.vocab_size
        )

    def is_checkpoint_tensor_used(self, name: str) -> bool:
        return name.startswith("mtp_") or (
            self.draft_vocab_ids is not None and name == "output.weight"
        )

    def _packed_weights_mapper(self) -> WeightsMapper:
        stacked: dict[str, tuple[str, int | str]] = {}
        for i in range(self.config.num_hidden_layers):
            attn = f"model.layers.{self.layer_offset + i}.self_attn"
            stacked[f"{attn}.wq."] = (f"{attn}.qkv_proj.", "q")
            stacked[f"{attn}.wk."] = (f"{attn}.qkv_proj.", "k")
            stacked[f"{attn}.wv."] = (f"{attn}.qkv_proj.", "v")
            stacked[f"{attn}.indexer.wk."] = (f"{attn}.indexer.wk_weights_proj.", 0)
            stacked[f"{attn}.indexer.weights_proj."] = (
                f"{attn}.indexer.wk_weights_proj.",
                1,
            )
        return WeightsMapper(orig_to_new_stacked=stacked)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mtp_weights = (
            (name, w) for name, w in weights if self.is_checkpoint_tensor_used(name)
        )
        if self.draft_vocab_ids is not None:
            mtp_weights = self._draft_head_rows(mtp_weights)
        latent_shortcut = bool(getattr(self.config, "latent_moe_shortcut", False))
        prepared = prepare_mistral5_weights(
            self,
            self.packed_modules_mapping,
            mtp_weights,
            lambda raw_name: (
                "lm_head.weight"
                if raw_name == "output.weight"
                else map_mistral5_mtp_weight_name(
                    raw_name, self.layer_offset, latent_moe_shortcut=latent_shortcut
                )
            ),
        )
        loader = AutoWeightsLoader(self)
        with check_packed_expert_load(self):
            loaded = loader.load_weights(prepared, mapper=self._packed_weights_mapper())
        # embed_tokens, and lm_head unless loaded here, are shared from the
        # target by `load_eagle_model`.
        return loaded | {"model.embed_tokens.weight", "lm_head.weight"}

    def _draft_head_rows(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        """Pass the proposal vocabulary's lm_head rows as the draft head."""
        assert self.draft_vocab_ids is not None
        for name, w in weights:
            if name == "output.weight":
                rows = self.draft_vocab_ids.to(w.device)
                yield name, w.index_select(0, rows)
            else:
                yield name, w
