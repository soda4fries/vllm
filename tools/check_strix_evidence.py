# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run with a CPU torch wheel. Probe CLI, switches, draft and scheduler warm-up."""

import os
import runpy
import site
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import yaml

root = Path(__file__).resolve().parents[1]


def scheduler(depth, enabled, draft, *, compile_metadata=False):
    from vllm.models.mistral.mistral_large5.amd import rdna_decode, rdna_draft_exact
    from vllm.v1.attention.backends.mla.indexer import (
        _BUILD_PREFILL_CHUNK_METADATA_KERNEL as metadata,
    )
    from vllm.v1.worker.gpu import warmup as w

    cfg = NS(
        num_scheduled_spec_tokens=depth,
        is_mm_encoder_only=False,
        parallel_config=NS(
            world_size_across_dp=1,
            decode_context_parallel_size=1,
            cp_kv_cache_interleave_size=1,
        ),
        scheduler_config=NS(max_num_batched_tokens=8192),
        model_config=NS(hf_text_config=NS()),
        attention_config=NS(sparse_mla_shard_q=False),
        num_lookahead_tokens=depth,
    )
    mr = NS(
        device="cpu",
        vllm_config=cfg,
        decode_query_len=depth + 1,
        max_num_reqs=16,
        max_num_tokens=8192,
        model_config=NS(get_vocab_size=lambda: 262144),
        is_pooling_model=False,
        is_encoder_decoder=False,
        is_last_pp_rank=False,
        scheduler_config=NS(max_num_seqs=16),
        model_state=NS(),
        max_model_len=32768,
        kv_cache_config=NS(kv_cache_groups=[], block_pool_ids=[]),
        speculative_config=NS(max_num_new_slots_for_drafting=depth) if depth else None,
        kv_block_zeroer=None,
        kv_connector=Mock(),
        speculator=Mock() if depth else None,
        adaptive_verification=None,
        rejection_sampler=None,
    )
    launches = []
    with (
        patch.object(rdna_decode, "GFX1151", True),
        patch.object(w.envs, "VLLM_ROCM_ML5_GFX1151_EVIDENCE_WARMUP", enabled),
        patch.object(w.envs, "VLLM_ROCM_ML5_RDNA_DRAFT_EXACT", draft),
        patch.object(rdna_draft_exact, "warmup") as prime,
        patch.object(
            metadata, "warmup", wraps=metadata.warmup if compile_metadata else None
        ) as chunks,
        patch.object(w, "num_committable_kv_blocks", return_value=128),
        patch.object(w, "ensure_kv_cache_blocks"),
        patch.object(w.torch.accelerator, "synchronize"),
    ):
        w.warmup_kernels(mr, launches.append, lambda _: None)
    if enabled:
        chunks.assert_called_once_with(cfg)
    else:
        chunks.assert_not_called()
    if enabled and draft and depth:
        prime.assert_called_once_with(mr.device)
    else:
        prime.assert_not_called()
    dec = [o for o in launches if o.num_scheduled_tokens and not o.scheduled_new_reqs]
    pure = []
    for i, step in enumerate(launches):
        if len(step.scheduled_new_reqs) != 1 or len(step.num_scheduled_tokens) != 1:
            continue
        req = step.scheduled_new_reqs[0]
        if not req.req_id.startswith("_v2_mixed_warmup_prefill_"):
            continue
        # A multi-request batch takes a different expert path at equal M.
        m = step.total_num_scheduled_tokens
        assert m == len(req.prompt_token_ids) == step.num_scheduled_tokens[req.req_id]
        assert req.sampling_params.prompt_logprobs == (
            0 if depth == 1 and m <= 32 else None
        )
        assert launches[i + 1].finished_req_ids == {req.req_id}
        pure.append(m)
    if not enabled:
        assert len(dec) == (10 if depth else 3) and not pure
        return ()
    assert pure == [
        *range(1, 49),
        49,
        128,
        389,
        513,
        2048,
        2049,
        4096,
        4097,
        8064,
        8177,
    ]
    if not depth:
        assert len(dec) == 3
        print("PASS AR warm-up", len(pure), "single prompts")
        return tuple(pure)
    sizes = {o.total_num_scheduled_tokens for o in dec}
    assert {1, 2, 3, 4} <= sizes  # OP3 decode domain, including drain.
    requests = {len(o.num_scheduled_tokens) for o in dec}
    for c in range(1, 17 if depth == 1 else 2):
        assert c in requests
        assert set(range(c, c * (depth + 1) + 1)) <= sizes
        assert any(
            len(o.num_scheduled_tokens) == c
            and o.total_num_scheduled_tokens == c * (depth + 1)
            for o in dec
        )
    pre = {o.total_num_scheduled_tokens for o in launches if o.scheduled_new_reqs}
    assert {49, 128, 513, 2048, 4096} <= pre
    if depth == 1:
        assert {129, 512, 1025} <= pre
    print(
        "PASS real warm-up scheduler, MTP",
        depth,
        "decode",
        sorted(sizes),
        "prefill",
        sorted(pre),
    )
    return tuple(pure)


def check_mx6_audit(file, row):
    audit = runpy.run_path(str(file / "audit.py"))["audit"]
    log = """Kernel JIT monitor activated jit_monitor_verbose=True
Strix Mixed-max map mx6: 88 matrices
Lossless pack: 40 matrices
GDP-in=32 MXFP4 dense=8 MXFP4
Strix MXFP4 wide, cached GDP panels=16
completed 58 prefill steps, single M1-48, wide aligned and tail through M8177
Application startup complete
POST /v1/chat/completions HTTP/1.1" 200
"""
    if row["env"]["VLLM_ROCM_ML5_MIXED_MAX"] == "mx6g5":
        log = log.replace("mx6: 88 matrices", "mx6g5: 200 matrices")
        log = log.replace("40 matrices", "41 matrices")
        log = log.replace("GDP-in=32 MXFP4 dense=8 MXFP4", "")
        log = log.replace("Strix MXFP4 wide, cached GDP panels=16", "")
    audit(row, log, False)
    for invalid in (
        log.replace("Lossless pack: 4", "Lossless pack: 12"),
        log.replace("Strix Mixed-max map mx6", "wrong marker"),
        log + "JIT compile",
    ):
        try:
            audit(row, invalid, False)
        except ValueError:
            continue
        raise AssertionError("Mixed-max audit accepted invalid evidence")


def main():
    if not __debug__:
        raise RuntimeError("Requires assertions")
    os.chdir(root)
    sys.path.insert(0, str(root))
    import torch

    import vllm

    assert torch.version.hip is torch.version.cuda is None
    assert Path(vllm.__file__).is_relative_to(root)
    vllm.__path__.append(str(Path(site.getsitepackages()[0]) / "vllm"))
    from vllm import envs
    from vllm.entrypoints.cli.serve import ServeSubcommand
    from vllm.entrypoints.common.cli_args import (
        FlexibleArgumentParser,
        validate_parsed_serve_args,
    )
    from vllm.model_executor.kernels.linear.mixed_precision import (
        rdna_int4_shortlist_gfx1151 as short,
    )
    from vllm.models.mistral.mistral_large5.amd import model, mtp, rdna_decode
    from vllm.models.mistral.mistral_large5.amd.gfx1201_draft import (
        DRAFT_VOCAB_SHA256,
        load_draft_vocab,
    )
    from vllm.v1.worker.gpu.spec_decode.mtp import config as mc

    assert Path(model.__file__).is_relative_to(root)
    file = Path("profiles/evidence")
    cfg = yaml.safe_load((file / "candidate.yaml").read_text())
    tree = cfg["candidate"].endswith("-tree")
    if tree:
        from vllm.models.mistral.mistral_large5.amd import tree4, tree4_runtime

        assert tree4_runtime.Tree4MTPSpeculator
    ml = "VLLM_ROCM_ML5_"
    g = ml + "GFX1151_"
    features = [ml + "DRAFT_SHORTLIST"] + [
        g + s
        for s in (
            "ROUTER_BF16",
            "MOE_OVERLAP",
            "EVIDENCE_WARMUP",
            "PACKED_SCALES_M4",
            "PACKED_SCALES",
            "INT4_WMMA",
            "ROUTE_BATCH",
            "CERTIFIED_HEAD",
        )
    ]
    features += [
        ml + "RDNA_DRAFT_EXACT",
        ml + "MOE_OUTPUT_ALIAS",
        "VLLM_MISTRAL_GFX1151_MQA_DECODE_TWIN",
    ]
    v3 = [g + k for k in ("ADAPT_ROWS", "RUNNER_UP", "GDP_STATELOG", "DRAFT_OVERLAP")]
    opt_in = [*v3, g + "TREE4", g + "DRAFT_PASS", ml + "DRAFT_MX4"]
    v3_rows = {
        f"{tier}-c1-{phase}"
        for tier in ("mixed", "released", "mx6g5")
        for phase in ("natural", "forced", "general", "code")
    }
    assert v3_rows <= cfg["rows"].keys()
    with patch.dict(os.environ, clear=True):
        assert not envs.VLLM_ROCM_ML5_GFX1151_EARLY_FORK
        for key in features + opt_in:
            assert getattr(envs, key) is False, key
    for key in opt_in:
        with patch.dict(os.environ, {key: "1"}, clear=True):
            assert getattr(envs, key) is True, key
    for depth in (0, 1, 3):
        for enabled in (False, True):
            for draft in (False, True):
                scheduler(depth, enabled, draft)
    assert len(cfg["rows"]) == 34
    assert {n for n in cfg["rows"] if n.startswith("mixedmax-")} == {
        "mixedmax-" + k
        for k in ("ar", "c1-natural", "c1-forced", "c1-general", "c1-code")
    }
    check_mx6_audit(file, cfg["rows"]["mixedmax-ar"])
    assert {n for n in cfg["rows"] if n.startswith("mx6g5-")} == {
        "mx6g5-" + k for k in ("ar", "c1-natural", "c1-forced", "c1-general", "c1-code")
    }
    check_mx6_audit(file, cfg["rows"]["mx6g5-ar"])
    parser = FlexibleArgumentParser(prog="vllm")
    ServeSubcommand().subparser_init(parser.add_subparsers(dest="subparser"))
    for name, row in cfg["rows"].items():
        env = cfg["env"] | row["env"]
        script = subprocess.check_output(
            [sys.executable, "-B", str(file / "render.py"), name], text=True
        )
        raw = subprocess.check_output(
            [
                "bash",
                "-euc",
                script + '\nprintf "%s\\0" "${TRAIN_SERVE[@]}"; printf "\\0"; env -0',
            ],
            env={"PATH": os.environ["PATH"], **dict.fromkeys(env, "stale")},
        )
        cmd, values = raw.decode().split("\0\0", 1)
        loaded = dict(v.split("=", 1) for v in values.split("\0") if v)
        for k, v in env.items():
            assert loaded.get(k) == (
                v.replace("@SRC@", str(root)) if v is not None else None
            ), k
        argv = cmd.split("\0")
        assert (
            argv[4:6] == ["serve", cfg["model"]]
            and argv[-1] == "--no-enable-prefix-caching"
        )
        args = parser.parse_args(argv[4:])
        validate_parsed_serve_args(args)
        psi8 = name.startswith(("mixed-c16", "released-c16"))
        assert args.prefill_schedule_interval == (8 if psi8 else 1), name
        assert args.enable_prefix_caching is False and args.tensor_parallel_size == 1
        assert args.compilation_config.inductor_compile_config["deterministic"]
        assert args.max_num_seqs == 16 and args.kv_cache_dtype == "fp8_ds_mla"
        depth = row["mtp"]
        with (
            patch.dict(os.environ, loaded, clear=True),
            patch.object(rdna_decode, "GFX1151", True),
        ):
            dense_map = {"mixedmax": "mx6", "mx6g5": "mx6g5"}.get(
                name.split("-")[0], "off"
            )
            adaptive = name in v3_rows
            assert dense_map == envs.VLLM_ROCM_ML5_MIXED_MAX
            if not tree:
                for key in opt_in:
                    expected = adaptive and key in v3
                    assert loaded[key] == str(int(expected)), key
                    assert getattr(envs, key) is expected, key
            early = envs.VLLM_ROCM_ML5_GFX1151_EARLY_FORK
            assert early == (
                adaptive or name.startswith(("mixedmax-c1-", "late16-c1-"))
            )
            if adaptive:
                assert depth == 3 and row["concurrency"] == 1
            assert not early or envs.VLLM_ROCM_ML5_GFX1151_MOE_OVERLAP
            for key in features:
                assert getattr(envs, key) == (
                    bool(depth) or key == g + "EVIDENCE_WARMUP"
                ), key
            if depth:
                spec = args.speculative_config
                assert spec["num_speculative_tokens"] == depth
                assert (spec.get("synthetic_acceptance_rates") == [0.0] * depth) == (
                    row["phase"] == "forced"
                )
                ids, _ = load_draft_vocab(
                    envs.VLLM_MISTRAL_GFX1151_DRAFT_VOCAB,
                    262144,
                    0,
                    expected_sha256=DRAFT_VOCAB_SHA256,
                )
                assert ids.numel() == short.SHAPE[0]
                draft = NS(lm_head=NS(), draft_vocab_ids=ids)
                with patch.object(short, "greedy_ids", return_value=ids[:1]) as call:
                    mtp.MistralLarge5MTP.compute_greedy_draft_ids(
                        draft, torch.zeros(1, 3072, dtype=torch.bfloat16)
                    )
                    call.assert_called_once()
                s = NS(
                    method="mtp",
                    num_speculative_tokens=depth,
                    use_multi_module_mtp=lambda: False,
                    draft_model_config=NS(
                        hf_config=NS(model_type="mistral_large5_mtp")
                    ),
                    draft_sample_method="greedy",
                    enable_adaptive_verification=False,
                    uses_dynamic_speculative_decoding=lambda: False,
                )
                with (
                    patch.object(mc, "current_platform", NS(is_rocm=lambda: True)),
                    patch.dict(
                        sys.modules,
                        {"vllm.platforms.rocm": NS(on_gfx1151=lambda: True)},
                    ),
                ):
                    cls = mc.MTPSpeculatorConfig.specialize(s)
                assert cls.speculator_class.endswith(".Tree4MTPSpeculator") == bool(
                    tree and depth == 3
                )
                assert (
                    cls.speculator_class.endswith(".AdaptRowsMTPSpeculator") == adaptive
                )
                if adaptive:
                    from vllm.models.mistral.mistral_large5.amd import adapt_rows

                    s.rejection_sample_method = spec.get(
                        "rejection_sample_method", "standard"
                    )
                    adapt_rows.validate(
                        NS(
                            speculative_config=s,
                            parallel_config=NS(world_size_across_dp=1),
                            lora_config=None,
                            cache_config=NS(
                                enable_prefix_caching=args.enable_prefix_caching,
                                cache_dtype=args.kv_cache_dtype,
                            ),
                        )
                    )
                if tree:
                    assert tree4.enabled(
                        NS(
                            speculative_config=s,
                            parallel_config=NS(world_size_across_dp=1),
                            lora_config=None,
                            cache_config=NS(
                                enable_prefix_caching=args.enable_prefix_caching,
                                cache_dtype=args.kv_cache_dtype,
                            ),
                        )
                    ) == (depth == 3)
            else:
                assert not args.speculative_config
        print("PASS startup", name)


if __name__ == "__main__":
    main()
