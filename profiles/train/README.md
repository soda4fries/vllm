# Strix Mixed c16 engineering row for Dec 28

Use `mixed-c16` with prefill scheduling interval 8, the strix-box-c c16 warm-up and 30 chat
prompts × 256 tokens. Mixed+B uses the certified head and MTP1. Wide MX4
prefill caches 16 layers. K4 adds INT4 WMMA, packed scales and route
batching with W2 zero skip. K5 fuses ReLU² in W1. Both independent reports
are pinned in the manifest. The default Mixed profile stays unchanged.

Run served greedy `PARITY=1` with K5 off and on, holding K4 fixed. After
loading the candidate, set `VLLM_ROCM_ML5_MX4_FUSED_RELU2=0` for the off
arm. For the Mixed+B+W timing control also set all three K4 flags to 0.
Use matched Mixed weights throughout. Real MXFP8 to MXFP4 packing is
lossy. Only switch on/off parity is expected. Keep the Mixed quality gate.

Watch the certified head at drain widths 1 and 2. K4 may change draft
NaN bits from 0x7FFF to 0x7FC0 for already nonfinite inputs. Target
verification is unaffected. GPU layerwise packed-scale reload is untested.

## Runner procedure

Use the assigned slot and lock. Stage the pinned image, model, extensions,
`mistral-common[image]==2.0.0rc1` and the usual audit harness. In a fresh
Bash process with clean per-start caches, run from the train root. Set
`ROW` to a name printed by the first command.

```bash
python3 -B profiles/train/render.py
settings=$(python3 -B profiles/train/render.py "${ROW:?}") || exit 1
source /dev/stdin <<< "$settings"
```

Use `"${TRAIN_SERVE[@]}"` for the harness server command with its assigned
port. Record the commit, row, resolved env and args. Require natural and
forced-rejection parity against matched AR, three fresh starts per row and
zero timed JIT or autotune. Return raw IDs, logprob deltas, guard logs and
per-start metrics. Stop on a failed gate and retain the first failure.
