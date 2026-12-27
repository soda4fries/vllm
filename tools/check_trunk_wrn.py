# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU check of the MI wide residual switch, operator arguments and deferred write."""

import os
import site
import sys
from importlib import reload
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

KEY = "VLLM_ROCM_ML5_WRN_FAST"


def check_calls(torch, wr, enabled):
    ops = torch.ops.vllm
    attn = wr.WideResidualConnection(3, 0.1)
    ffn = wr.WideResidualConnection(3, 0.1)
    reader, shortcut = wr.WideResidualReadout(3), wr.WideResidualReadout(3)
    norm = NS(weight=torch.ones(8), variance_epsilon=1e-5)
    second = NS(weight=torch.ones(8), variance_epsilon=1e-5)
    consumer = NS(_input_quant_key=wr.kMxfp8Dynamic)
    for m in (1, 4, 128, 257, 8192):
        x = torch.zeros((m, 24), dtype=torch.bfloat16)
        update, shared, extra = (x.new_empty((m, 8)) for _ in range(3))
        raw, skip = torch.empty_like(update), torch.empty_like(update)
        q = update.new_empty(update.shape, dtype=torch.float8_e4m3fn)
        scale = update.new_empty((m, 1), dtype=torch.uint8)
        fp32 = x.float()
        with (
            patch.object(
                ops, "ml5_write_read_norm", return_value=[fp32, q, scale]
            ) as old,
            patch.object(
                ops, "ml5_peek_norm", create=True, return_value=[q, scale]
            ) as peek,
            patch.object(ops, "ml5_prior_write_read_norm", create=True) as read,
        ):
            state, act, a, b = attn.write_read_norm(
                x, update, None, ffn, norm, consumer=consumer, ffn=True
            )
            assert act.data is q and act.scale is scale and a is b is None
            first = (attn.write_logit, attn.retention_logit)
            args = (*first, ffn.read_logit, norm.weight, 0.1, 1e-5)
            if enabled:
                peek.assert_called_once_with(x, update, *args, True)
                assert state == (x, update, *first)
                old.assert_not_called()
            else:
                old.assert_called_once_with(
                    x, update, None, *args, None, None, True, True, False
                )
                assert state is fp32
                peek.assert_not_called()
            for prior in (True, False):
                initial = state if prior else x
                for dual, quant, final in (
                    (True, True, False),
                    (True, False, False),
                    (False, False, False),
                    (False, False, True),
                ):
                    old.reset_mock()
                    read.reset_mock()
                    out = (
                        [x, raw]
                        + ([skip] if dual else [])
                        + ([q, scale] if quant else [])
                    )
                    old.return_value = read.return_value = out
                    result, y, r, s = ffn.write_read_norm(
                        initial,
                        shared,
                        extra,
                        reader,
                        norm,
                        shortcut=shortcut if dual else None,
                        shortcut_norm=second if dual else None,
                        consumer=consumer if quant else None,
                        final=final,
                    )
                    args = (
                        shared,
                        extra,
                        ffn.write_logit,
                        ffn.retention_logit,
                        reader.read_logit,
                        norm.weight,
                        0.1,
                        1e-5,
                        shortcut.read_logit if dual else None,
                        second.weight if dual else None,
                        quant,
                    )
                    if enabled:
                        prefix = (update, *first) if prior else (None, None, None)
                        read.assert_called_once_with(x, *prefix, *args, final)
                        old.assert_not_called()
                    else:
                        old.assert_called_once_with(initial, *args, False, final)
                        read.assert_not_called()
                    assert result is x and r is (raw if dual else None)
                    assert s is (skip if dual else None)
                    if quant:
                        assert y.data is q and y.scale is scale
                    else:
                        assert y is raw


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    for key in list(os.environ):
        if key.startswith("VLLM_"):
            del os.environ[key]
    os.environ.update(
        VLLM_TARGET_DEVICE="cpu",
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
        COMPILE_ONLY="1",
        FLYDSL_GPU_ARCH="gfx950",
        VLLM_MISTRAL_WIDE_RES_FLYDSL="1",
        VLLM_ROCM_USE_AITER="1",
        VLLM_ROCM_USE_AITER_RMSNORM="1",
        VLLM_BATCH_INVARIANT="0",
    )
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    import torch

    import vllm

    assert torch.version.hip is None and torch.version.cuda is None
    vllm.__path__.append(str(Path(site.getsitepackages()[0]) / "vllm"))
    from vllm import envs
    from vllm.models.mistral.mistral_large5.amd import rdna_decode
    from vllm.models.mistral.mistral_large5.amd import wide_residual as wr

    assert Path(wr.__file__).is_relative_to(root)
    envs.disable_envs_cache()
    fast = wr.__package__ + ".gfx950_wrn_fast"
    with patch.object(rdna_decode, "GFX950", True):
        for value in (None, "off", "flydsl"):
            if value:
                os.environ[KEY] = value
            assert envs.compile_factors()[KEY] == (value or "off")
            reload(wr)
            enabled = value == "flydsl"
            assert wr.FUSED_WIDE and wr.DEFER_WRITE is enabled
            assert (fast in sys.modules) == enabled
            check_calls(torch, wr, enabled)
            print("PASS WRN call arguments, streams and outputs", value or "unset")
        with patch.dict(os.environ, VLLM_BATCH_INVARIANT="1"):
            assert not reload(wr).DEFER_WRITE
    with patch.object(rdna_decode, "GFX950", False):
        assert not reload(wr).DEFER_WRITE
    print("PASS compile factors, lazy import, batch invariant and architecture guards")


if __name__ == "__main__":
    main()
