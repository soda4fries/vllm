# Strix 24-hour evidence run

Strix trunk stack v2 keeps the c16 metadata warm-up. Only the Mixed
and late16 c1 evidence rows enable VLLM_ROCM_ML5_GFX1151_EARLY_FORK=1
with VLLM_ROCM_ML5_GFX1151_MOE_OVERLAP=1. AR and Released+B keep the
usual fork ordering. Check the early fork log before ready on both
eligible tiers. Require three fresh starts per timed row.
Read candidate.yaml for the branch, sources, image, model and pins. The
older profiles/train files describe the parent and are inactive here.

| Tier prefix | Target | Extra settings |
| --- | --- | --- |
| mixed | Mixed+B+W | K5, wide MX4 prefill, 16 cached layers |
| late16 | late16+B | Wide GDP, 8 cached layers |
| released | Released+B | Lossless target with certified head |

Each MTP arm enables K4, f845d0a5e4 side-stream MoE, 940dfc2b10 BF16
routers, bd9ce8332e packed M1–4 scales and 0c8cc56047 shortlist. The
draft vocabulary is compact even for c16 so the shortlist can run at
one row during drain. This changes proposals versus the original c16
train. The target verification and parity bar stay fixed. K4 uses
INT4 WMMA at 9–16 rows and batch routing at 17–48. The new switches
default to off. The dynamic tree is excluded.

## Stack v1

All MTP rows enable these default-off paths from 2f2aa8eaad and OP3.
The AR controls set all three to zero. The separate gfx1201 router
switch remains off.

| Switch | Scope |
| --- | --- |
| VLLM_ROCM_ML5_RDNA_DRAFT_EXACT=1 | Eager draft RMSNorm, add-norm and clamped ReLU² |
| VLLM_MISTRAL_GFX1151_MQA_DECODE_TWIN=1 | OP3 sparse decode twin for eligible M1–4 |
| VLLM_ROCM_ML5_MOE_OUTPUT_ALIAS=1 | Skip the output copy for compatible routed experts |

The no-copy path preserves specialized side-stream output buffers.
Record the “Routed experts reduce into the MoE output” log when eligible.
The switch alone does not establish that an alias was used. Check draft
registration and OP3 before ready. The evidence warm-up primes both
draft norm widths, both weight types, residual and plain paths, and ReLU².
The scheduler drains through the OP3 widths on the actual KV cache.

The draft fix in 7024a3fbb9 preserves the NaN payload convention of
the reference. With MoE overlap on, the target side stream writes its
own buffer and bypasses aliasing. The three paths together saved about
0.6 ms per c1 window in the verifier’s scaled replay. Use same-tier AR
controls and stop on any real-input byte or served token mismatch.

## Runner

Check out the named ref in the pinned image. Use the existing strix-box-c
runner with its lease, lock, extension overlay, mistral_common wheel,
host monitoring, A17 guard and fresh per-start caches. Run from the
checkout. Render in a fresh shell per server. The renderer checks source
and config hashes. Set QUALITY to the staged campaign quality directory.

```bash
python3 -B profiles/evidence/render.py
row=mixed-c1-natural
settings=$(python3 -B profiles/evidence/render.py "$row") && eval "$settings" || exit 1
python3 -B "$QUALITY/lease.py" gfx1151 packed-serve "${TRAIN_SERVE[@]}"
```

For each tier run its AR reference first, then c1 and c16 natural and
forced rows. For example, use mixed-ar, mixed-c1-natural, mixed-c1-forced,
mixed-c16-natural and mixed-c16-forced. Use the same 16 long prompts
and 256 greedy tokens. Compare token IDs with the same tier's AR.
Request no logprobs or grammar on the MTP path. Confirm zero accepts
on forced rejection. Stop at the first mismatch. The full-head AR
control shares only the evidence warm-up and the tier settings. Draft,
certification and experimental MoE switches remain off.

After parity, run three fresh starts per requested timing arm.
Use -c1-general for 30 prompts × 256, -c1-code for the native greedy
BetterBench code preset and -c16 for 30 prompts × 256 at concurrency 16.
Keep the individual starts and report the median and range.

Capture the server log before launch. Do the first sweep immediately
after ready, with no prior client priming. Include short and wide
prefill, a single greedy decode, drain and mixed batches at c16.
Require zero JIT or autotuning events from ready onward. Run the log
check after the sweep and after timing. Save the log, guard result,
token IDs, startup duration, memory, counters, clocks and timings.
The log check supplements the campaign guard and per-worker audit.

```bash
python3 -B profiles/evidence/audit.py "$row" "$SERVER_LOG"
```

## Cold start check

VLLM_ROCM_ML5_GFX1151_EVIDENCE_WARMUP defaults off. All evidence rows,
including same-tier AR controls, opt in. Each startup runs one sweep
using disposable scheduler requests before readiness. The scheduler
synchronizes and releases each request before reusing the staging slots.

| Inputs | Dispatch |
| --- | --- |
| Single prompts M1–48 | M-specialized GDP, shared projections and dense W1/W2 |
| M5–48, 10 routes per token | Single-request W1 GEMV and grouped zero-skip W2 |
| M7–12, M13–25, M26–48 | Route blocks 128, 256, 512 with both 16-divisibility classes |
| M49, 128, 389, 513 | Short prefill and the GDP client probe |
| M2048/2049, 4096/4097, 8064/8177 | Both BF16 tail keys, including panels and the Mixed W1 epilogue |

Before the prompt sweep the worker primes `BuildPrefillChunkMetadataKernel`.
Its block size is fixed at 1024 for every chunk length. Leading decodes
can shift the int32 sequence lengths off a 16-byte boundary. The offline
prefill test cross-compiles the indexer’s 36 keys and replays c8 and c16
with every leading decode count and different query-slice bounds.

The largest pair leaves room for draft slots under the 8192-token cap.
The dense GEMM takes the row count at runtime and specializes on whether
the final 128-row tile is partial. Require a single completion line before
ready for 58 steps at c1 or 61 at c16. The latter includes three mixed
batches. Check every server including AR from the original ready marker.
Keep the external width sweep, parity clients and A17 timing guard intact.

## CPU reproduction

Use the campaign CPU torch environment. The scheduler test replays the
worker's warm-up with GPU execution replaced by a recorder. It checks
M1–4 at c1, M1–32 at c16 and prefill boundaries. The norms test
cross-compiles both heads offline. Only a cold server run can establish
zero post-ready compiles across the whole stack.

```bash
python3 -B tools/check_strix_evidence.py
python3 -B tools/check_strix_norms.py
python3 -B tools/check_strix_stack.py
STRIX_OFFLINE_FLYDSL=1 python3 -B tools/check_strix_prefill.py
python3 -B tools/check_trunk.py
```
