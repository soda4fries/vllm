# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline R9700 train startup. Run from a train checkout with a CPU torch wheel."""

import os
import site
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import regex as re
import yaml

ROOT = Path(__file__).resolve().parents[1]
STRIX = "VLLM_ROCM_ML5_GFX1151_CERTIFIED_HEAD"


def check_head(method, tier, depth):
    import torch

    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.models.mistral.mistral_large5.amd import gfx1201_mx8_kernel

    weight = torch.arange(256).reshape(8, 32).remainder(11).bfloat16()
    if tier == "dense_mxfp8":
        weight = weight.to(torch.float8_e4m3fn)
    head = NS(
        quant_method=method,
        weight=weight,
        weight_scale=torch.ones(8, 1, dtype=torch.uint8),
    )
    calls = []

    def project(x, w, scales, *, head):
        assert head and scales.shape == (8, 1)
        calls.append(x.shape[0])
        return x.float() @ w.float().T

    # Keep the actual logits processor, quant method and custom op. Only
    # replace the device kernel behind the environment-dependent dispatch.
    mod = "vllm.model_executor.kernels.linear.mxfp8.rdna_mx8_exact"
    with (
        patch.dict(sys.modules, {mod: NS(rdna_mx8_linear=project)}),
        patch.object(gfx1201_mx8_kernel, "check_shape") as check,
    ):
        for rows in range(1, depth + 2):
            x = torch.arange(rows * 32).reshape(rows, 32).bfloat16()
            y = LogitsProcessor._apply_head(NS(head_dtype=torch.float32), head, x, None)
            assert y.dtype == torch.float32 and torch.equal(
                y, x.float() @ weight.float().T
            )
    assert calls == (list(range(1, depth + 2)) if tier else [])
    assert check.call_count == (depth + 1 if tier == "dense_mxfp8" else 0)


def check_row(data, row):
    import torch

    from vllm import envs
    from vllm.config.speculative import SpeculativeConfig
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.lossless_pack import gfx1201_head
    from vllm.model_executor.layers.quantization.online import fp8
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
    from vllm.models.mistral.mistral_large5.amd import (
        dense_mixed,
        gfx1201_mx8,
        model,
    )

    spec = data["speculative-config"]
    depth = spec["num_speculative_tokens"]
    assert depth == row["mtp"]
    cfg = NS(
        model_config=NS(dtype=torch.bfloat16),
        additional_config=data["additional-config"],
        cache_config=NS(cache_dtype=data.get("kv-cache-dtype")),
        lora_config=None,
        speculative_config=NS(
            method=spec["method"],
            num_speculative_tokens=depth,
            kv_cache_dtype="bfloat16",
            draft_lm_head_quantization=SpeculativeConfig._parse_draft_lm_head_quantization(
                spec["draft_lm_head_quantization"]
            ),
        ),
    )
    with patch.object(model, "GFX1201", True):
        assert not model._use_wide_prefill(cfg)
        net = NS(model=NS(embed_tokens=NS(weight=torch.empty(1))))
        with (
            patch("vllm.config.get_current_vllm_config", return_value=cfg),
            patch.object(model, "warmup_gfx1201") as warm,
        ):
            model.MistralLarge5ForCausalLM.process_weights_after_loading(net)
            warm.assert_called_once_with(cfg, torch.device("cpu"))
    with patch.object(gfx1201_head, "pack_target_head") as pack:
        finalize_model_weights(torch.nn.Linear(32, 8))
        assert pack.call_count == int(envs.VLLM_ROCM_GFX1201_PACKED_HEAD)
    opts = cfg.additional_config.get("ml5_dense", {})
    tier = opts.get("tier")
    if tier:
        path = gfx1201_mx8.validate_recipe(cfg)
        for rank in range(2):
            _, local = gfx1201_mx8.load_draft_vocab(
                path, 262144, rank, expected_sha256=gfx1201_mx8.DRAFT_VOCAB_SHA256
            )
            assert local.numel() == 32768
        with patch.object(fp8, "get_current_vllm_config", return_value=cfg):
            method = gfx1201_mx8.PackedHead()
        method.gpu = "gfx1201"
        if tier == "dense_mxfp8":
            assert opts["backend"] == "rdna_exact" and len(opts["gdp_layers"]) == 19
            method.project = partial(gfx1201_mx8.project, exact=True)
        else:
            assert tier == "dense_mxfp4_mixed"
            method.project = dense_mixed.rdna_projection()
        method.processed = True
        method.shape = (8, 32)
    else:
        method = UnquantizedLinearMethod()
    check_head(method, tier, depth)


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import torch

    import vllm

    assert torch.version.hip is torch.version.cuda is None
    assert Path(vllm.__file__).is_relative_to(ROOT)
    vllm.__path__.append(str(Path(site.getsitepackages()[0]) / "vllm"))
    from vllm import envs

    manifest = Path(
        sys.argv[1] if len(sys.argv) > 1 else "profiles/train/candidate.yaml"
    )
    train = yaml.safe_load(manifest.read_bytes())
    assert train["candidate"].endswith("/r97") and train["rows"]
    sources = list(Path("vllm").rglob("*.py"))
    reads = set()
    for source in sources:
        reads.update(re.findall(r"\benvs\.(VLLM_\w+)", source.read_text()))
    for name, row in train["rows"].items():
        settings = train["env"] | row["env"]
        with patch.dict(os.environ):
            envs.disable_envs_cache()
            for k, v in settings.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            check_row(yaml.safe_load(Path(row["config"]).read_bytes()), row)
            keys = reads | {k for k in settings if k.startswith("VLLM_")}
            assert not (keys - envs.environment_variables.keys()), sorted(
                keys - envs.environment_variables.keys()
            )
            for key in keys:
                getattr(envs, key)
            assert getattr(envs, STRIX) is False
            if envs.VLLM_ROCM_ML5_GFX1201_MOE_OVERLAP:
                assert settings["GPU_MAX_HW_QUEUES"] == "2"
                assert row["tp"] == 2
                if settings["VLLM_ROCM_ML5_GFX1201_MOE_OVERLAP_48"] == "1":
                    assert row["concurrency"] == 16 and row["mtp"] == 2
                else:
                    assert row["concurrency"] == 1
            print(
                "PASS",
                name,
                "startup and FP32 logits,",
                len(keys),
                "registered env reads",
                flush=True,
            )
    with patch.dict(os.environ):
        os.environ.pop(STRIX, None)
        assert getattr(envs, STRIX) is False
        for value in ("1", "TRUE", "0", "false", ""):
            os.environ[STRIX] = value
            assert getattr(envs, STRIX) is (value in ("1", "TRUE"))
    print("PASS Strix flag defaults off and accepts only 1/true")


if __name__ == "__main__":
    main()
