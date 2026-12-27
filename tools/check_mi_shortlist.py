# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU draft dispatch at the c1/c8 graph sizes. No model weights or GPU."""

import os
import site
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
SHORT = "VLLM_ROCM_ML5_DRAFT_SHORTLIST"
HEAD = "VLLM_ROCM_ML5_GFX950_CERTIFIED_HEAD"
TP2 = "VLLM_ROCM_ML5_TP2_ASSIST"


def widths(profile):
    """Use the worker's full-graph lookup without capturing a graph."""
    import torch

    from vllm.config import CUDAGraphMode, VllmConfig
    from vllm.v1.worker.gpu import cudagraph_utils as cg
    from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import (
        SpeculatorCudaGraphManager,
    )

    cfg = yaml.safe_load((ROOT / "profiles" / profile).read_bytes())
    spec = cfg["speculative-config"]
    depth = spec["num_speculative_tokens"]
    assert depth == 3 and spec["draft_lm_head_quantization"] == "fp8"
    assert spec.get("draft_sample_method", "greedy") == "greedy"
    sizes = cfg["compilation-config"]["decode_cudagraph_capture_request_sizes"]
    slots = max(sizes)
    config = NS(
        scheduler_config=NS(max_num_seqs=slots),
        parallel_config=NS(tensor_parallel_size=cfg["tensor-parallel-size"]),
        model_config=NS(max_model_len=cfg["max-model-len"]),
        speculative_config=NS(speculator_config=NS(one_token_draft_decodes=True)),
        num_speculative_tokens=depth,
        compilation_config=NS(
            use_breakable_cudagraph=False,
            prefill_cudagraph_capture_token_sizes=[],
            decode_cudagraph_capture_request_sizes=sizes,
            max_cudagraph_capture_size=slots * (depth + 1),
            max_decode_cudagraph_capture_tokens=None,
        ),
    )
    grid = VllmConfig.get_draft_decode_cudagraph_request_sizes(config)
    result = []
    for length, requests in [(depth + 1, sizes), (1, grid)]:
        with (
            patch.object(
                cg,
                "get_pp_group",
                return_value=NS(is_first_rank=True, is_last_rank=True),
            ),
            patch.object(
                cg.current_platform, "get_global_graph_pool", return_value=None
            ),
        ):
            manager = SpeculatorCudaGraphManager(
                config,
                torch.device("cpu"),
                CUDAGraphMode.FULL_DECODE_ONLY,
                {length: slots},
                decode_request_sizes=requests,
            )
        manager._graphs_captured = True
        rows = []
        for n in range(1, slots + 1):
            desc = manager.dispatch(n, n * length, length, 0)
            assert desc.cg_mode == CUDAGraphMode.FULL
            rows.append(desc.dummy_num_reqs(slots))
        assert rows[0] == 1 and all(m > 1 for m in rows[1:])
        result.append(rows)
    print(
        "PASS",
        profile,
        "requests 1..",
        slots,
        "first and later draft graph rows",
        result,
    )
    return result


def check():
    sys.path.insert(0, str(ROOT))
    import torch

    import vllm

    assert torch.version.hip is torch.version.cuda is None
    assert Path(vllm.__file__).is_relative_to(ROOT)
    vllm.__path__.append(str(Path(site.getsitepackages()[0]) / "vllm"))
    from vllm import envs
    from vllm.model_executor.layers.quantization.online import fp8
    from vllm.models.mistral.mistral_large5.amd import (
        gfx950_draft_shortlist as short,
    )
    from vllm.models.mistral.mistral_large5.amd import mtp, rdna_decode
    from vllm.v1.worker.gpu.sample import greedy_argmax
    from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import speculator as ar

    envs.disable_envs_cache()
    os.environ.pop(SHORT, None)
    os.environ.pop("VLLM_MISTRAL_GFX1151_DRAFT_VOCAB", None)
    assert not getattr(envs, SHORT)
    c1 = widths("released.yaml")
    first, later = widths("c8-pf6.yaml")
    assert c1 == [[1], [1]]
    with ExitStack() as stack:
        enter = stack.enter_context
        # Exercise real draft construction, replacing the transformer and
        # distributed weights. The head stores full-size meta tensors.
        enter(patch.object(mtp, "get_draft_quant_config", return_value=None))
        enter(
            patch.object(mtp, "MistralLarge5MTPModel", return_value=torch.nn.Module())
        )
        enter(
            patch.object(
                mtp, "ParallelLMHead", side_effect=lambda *a, **kw: torch.nn.Module()
            )
        )
        full = Mock(
            side_effect=lambda layer, x: torch.tensor([[0.0, 2.0, 1.0]]).repeat(
                len(x), 1
            )
        )
        enter(patch.object(mtp, "LogitsProcessor", return_value=full))
        enter(
            patch.object(
                greedy_argmax, "greedy_argmax", side_effect=lambda x: x.argmax(-1)
            )
        )
        real_pick = short.pick
        pick = enter(patch.object(short, "pick", return_value=torch.tensor([7])))
        enter(patch.object(ar, "update_draft_inputs"))
        cfg = NS(
            speculative_config=NS(
                num_speculative_tokens=3,
                draft_lm_head_quantization="fp8",
                draft_model_config=NS(
                    head_dtype=torch.bfloat16,
                    hf_config=NS(
                        get_text_config=lambda: NS(
                            vocab_size=short.V, hidden_size=short.K
                        )
                    ),
                ),
            ),
            model_config=NS(
                get_total_num_hidden_layers=lambda: 40, max_model_len=131072
            ),
            parallel_config=NS(tensor_parallel_size=1),
            quant_config=None,
            additional_config={},
        )
        for enabled, arch, tp, assist in [
            (False, 950, 1, 0),
            (True, 1151, 1, 0),
            (True, 1201, 1, 0),
            (True, 1201, 2, 1),
            (True, 950, 2, 0),
            (False, 950, 2, 1),
            (True, 950, 2, 1),
            (True, 950, 1, 1),
            (True, 950, 1, 0),
        ]:
            os.environ[SHORT] = str(int(enabled))
            os.environ[TP2] = str(assist)
            os.environ[HEAD] = "flydsl" if enabled else "off"
            cfg.parallel_config.tensor_parallel_size = tp
            for chip in (950, 1151, 1201):
                enter(patch.object(mtp, f"GFX{chip}", arch == chip))
            enter(patch.object(rdna_decode, "GFX950", arch == 950))
            model = mtp.MistralLarge5MTP(vllm_config=cfg)
            active = enabled and arch == 950 and tp <= 1 + assist
            assert not hasattr(model, "draft_vocab_ids")
            assert getattr(model, "draft_vocab_greedy_remap", False) == active
            # gfx1201 installs its head at weight load.
            layer = torch.nn.Module() if arch == 1201 else model.lm_head
            layer.tp_size, layer.tp_rank = tp, 0
            # CPU loader hook including the architecture check. A sharded
            # vocabulary gets a shortlist of its own rows, and only on request.
            v = short.V // tp
            weight = torch.empty(v, short.K, device="meta")
            method = Mock()
            method.get_weight_for_quantization.return_value = weight
            with (
                patch.object(fp8, "is_weights_pre_processed", return_value=False),
                patch.object(fp8, "_is_tp_sharded", return_value=False),
                patch.object(
                    fp8,
                    "_fp8_channel_scale",
                    return_value=torch.empty(v, 1, device="meta"),
                ),
                patch.object(
                    fp8,
                    "_fp8_quant_per_channel",
                    return_value=weight.to(torch.float8_e4m3fn),
                ),
                patch.object(fp8, "expose_input_quant_key"),
                patch.object(
                    short, "build_codes", return_value=(torch.empty(1),) * 3
                ) as build,
            ):
                fp8.Fp8PtpcOnlineLinearMethod.process_weights_after_loading(
                    method, layer
                )
                assert build.call_count == int(active)
            assert hasattr(layer, "shortlist_codes") == active
        print("PASS off, gfx1151, gfx1201, gfx950 TP1 and opt-in TP2 FP8 registration")

        # Each rank scans half of the rows and both finish the same gathered pairs.
        layer = NS(
            shortlist_columns=torch.empty(short.COLUMNS),
            shortlist_codes=torch.empty(short.WAVES // 2, 1),
            shortlist_terms=None,
            weight=torch.empty(short.K, short.V // 2, device="meta"),
            weight_scale=None,
        )
        x = torch.zeros(1, short.K, dtype=torch.bfloat16)
        for rank in (0, 1):
            layer.tp_rank = rank
            both = torch.empty(short.WAVES, 2)
            with (
                patch.object(short, "pick", real_pick),
                patch.object(short, "_go") as go,
                patch.object(short, "_planes"),
                patch.object(short, "_finish"),
                patch.object(short, "_scan") as scan,
                patch.object(
                    short, "tensor_model_parallel_all_gather", return_value=both
                ) as gather,
            ):
                short.greedy_ids(layer, x)
            scan.assert_called_once_with(
                short.COLUMNS, short.WAVES // 2, rank * short.V // 2
            )
            assert gather.call_args.args[0].shape == (short.WAVES // 2, 2)
            assert gather.call_args.args[0].dtype == torch.float32
            assert go.call_args_list[-1].args[1] is both
        print("PASS TP2 row offsets and one gather of the wave winners")

        obj = object.__new__(MTPSpeculator)
        obj.model = model
        obj.use_local_argmax_reduction = False
        obj.acceptance_estimator = obj.draft_logits = obj.pcp_manager = None
        obj.draft_watermarker = None
        obj.use_fp64_gumbel = False
        obj.idx_mapping = torch.arange(8)
        obj.input_buffers = NS(positions=torch.arange(32))
        obj.last_token_indices = torch.arange(3, 32, 4)
        obj.sample_src_positions = torch.zeros(8, dtype=torch.long)
        obj.temperature = obj.seeds = torch.zeros(8)
        obj.draft_tokens = torch.empty(8, 3, dtype=torch.long)
        obj.current_draft_step = torch.tensor(0)
        obj.hidden_states = torch.empty(8, short.K, dtype=torch.bfloat16)
        obj.max_model_len_gpu = None
        obj._prepare_eplb_forward = Mock()

        def forward(n, *args, **kwargs):
            hidden = torch.empty(n, short.K, dtype=torch.bfloat16)
            return hidden, hidden

        obj._run_model = forward
        for n, m in zip(first, later, strict=True):
            pick.reset_mock()
            full.reset_mock()
            obj._prefill(n, n * 4, None, None, None)
            assert obj.draft_tokens[0, 0].item() == (7 if n == 1 else 1)
            for step in (1, 2):
                obj.current_draft_step.fill_(step)
                obj._decode(m, m, None, None, None, ar.CUDAGraphMode.FULL, 3)
            assert pick.call_count == int(n == 1) + 2 * int(m == 1)
            assert pick.call_count + full.call_count == 3
        print("PASS c8 MTP3 full head at 2-8 active, three shortlist picks at one")

        pick.reset_mock()
        x = obj.hidden_states[:1]
        args = (x, *(torch.zeros(1) for _ in range(5)))
        with patch(
            "vllm.v1.worker.gpu.spec_decode.speculator.gumbel_sample",
            return_value=torch.tensor([2]),
        ) as sample:
            assert (
                obj.sample_draft(*args, NS(values=None, row_mapping=None)).item() == 2
            )
            assert sample.call_count == 1
        obj.acceptance_estimator = Mock()
        obj.draft_token_confidence_probs = torch.zeros(8, 3)
        assert obj.sample_draft(*args, None).item() == 1
        assert not pick.called
        assert model.compute_greedy_draft_ids(x.float()).item() == 1
        del model.lm_head.shortlist_codes
        assert model.compute_greedy_draft_ids(x).item() == 1
        assert not pick.called
        print("PASS probabilistic, adaptive, non-BF16 and missing-proxy fallback")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    os.environ.update(
        COMPILE_ONLY="1", FLYDSL_GPU_ARCH="gfx950", VLLM_TARGET_DEVICE="cpu"
    )
    check()
