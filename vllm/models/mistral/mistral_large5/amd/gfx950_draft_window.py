# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in TP1 MTP3 scheduling experiment. Keep deployed math and launch shapes."""

import os

import torch

from vllm import envs
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.models.mistral.mistral_large5.amd import rdna_decode
from vllm.models.mistral.mistral_large5.amd.gfx950_tp1_route_up import (
    MistralLatentMoERouteUp,
)
from vllm.models.mistral.mistral_large5.amd.moe import MistralLatentMoE
from vllm.models.mistral.mistral_large5.amd.wide_residual import FUSED_WIDE
from vllm.v1.attention.ops.metadata import compute_token_to_req_indices

logger = init_logger(__name__)


def _require_packed_slot_refresh() -> None:
    from vllm.models.kimi_k3.common.dsa_cache import KimiK3IndexerMetadataBuilder

    # The inherited update only refreshes the request block table. Require
    # the packed-slot override even if a runner overlays an older Kimi tree.
    if not callable(
        vars(KimiK3IndexerMetadataBuilder).get("update_draft_decode_metadata")
    ):
        raise RuntimeError(
            "NC_A7_PIPE and C1_WINDOW require packed index slot refresh (3ad5ff970f)"
        )


def enabled(config: VllmConfig, flag: str) -> bool:
    if flag == "NC_A7_PIPE" and os.getenv(flag) == "1":
        _require_packed_slot_refresh()
    p = config.parallel_config
    s = config.speculative_config
    return (
        os.getenv(flag) == "1"
        and rdna_decode.GFX950
        and FUSED_WIDE
        and p.world_size_across_dp == p.tensor_parallel_size == 1
        and p.prefill_context_parallel_size == p.decode_context_parallel_size == 1
        and not p.use_ubatching
        and not p.enable_expert_parallel
        and s is not None
        and s.method == "mtp"
        and s.num_speculative_tokens == 3
        and not s.enable_adaptive_verification
        and not envs.VLLM_MISTRAL_MTP_SUFFIX_ASSIST
        and (
            not envs.VLLM_MISTRAL_MTP_SUFFIX_CONSENSUS or os.getenv("NC_A7_SKIP") == "1"
        )
    )


def one_graph(config: VllmConfig) -> bool:
    """Whether the draft decode passes, with their metadata, share one CUDA graph."""
    p = config.parallel_config
    s = config.speculative_config
    if envs.VLLM_ROCM_ML5_C1_WINDOW:
        _require_packed_slot_refresh()
    return (
        envs.VLLM_ROCM_ML5_C1_WINDOW
        and rdna_decode.GFX950
        and p.world_size_across_dp == p.tensor_parallel_size <= 2
        and p.prefill_context_parallel_size == p.decode_context_parallel_size == 1
        and not p.use_ubatching
        and s is not None
        and s.method == "mtp"
        and s.num_speculative_tokens == 3
        and not s.enable_adaptive_verification
    )


def draft_class(config: VllmConfig, shortcut: bool) -> type[MistralLatentMoE]:
    if shortcut and envs.VLLM_ROCM_ML5_TP1_ROUTE_UP and enabled(config, "NC_A7_ROUTE"):
        return DraftRouteUp
    return MistralLatentMoE


class DraftRouteUp(MistralLatentMoERouteUp):
    draft_overlap = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if not self.route_up_active:
            raise ValueError("A7 requires TP1 shortcut route-up at 3072x768")
        self.overlap_max_rows = 4

    def route_up(self, shortcut: torch.Tensor) -> torch.Tensor:
        if (
            shortcut.shape[0] <= 4
            and torch.cuda.is_current_stream_capturing()
            and torch.cuda.current_stream() == self.side
        ):
            logger.info_once(
                "A7 captured draft route-up on side M=%d", shortcut.shape[0]
            )
        return super().route_up(shortcut)


def refresh(metadata) -> None:
    # The autoregressive loop refreshes seq_lens, slots and block tables
    # in place. Refill the shared token map after a possible prefill.
    n = metadata.num_actual_tokens
    if n == 1 and torch.cuda.is_current_stream_capturing():
        logger.info_once("A7 captured draft metadata refresh M=1")
    compute_token_to_req_indices(metadata.query_start_loc, metadata.token_to_req, n, n)
