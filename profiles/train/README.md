# R9700 TP2 engineering rows based on train 20261224-0510

The pinned runtime includes pending experiments on top of `23bc5c3aa6`.
All new settings are off in these rows. Default dispatch stays serial. Render
an explicit row in a fresh process before initializing HIP.

| Workload | Control, one queue | Candidate, two queues |
| --- | --- | --- |
| Mixed c1, BetterBench 0.6.1 weighted | `mixed-c1-weighted-off` | `mixed-c1-weighted` |
| Mixed c1, real-30 × 256 | `mixed-c1-off` | `mixed-c1` |
| Released c1, verified comparison | `released-c1` | `released-c1-q2` |
| late16 c1, verified comparison | `late16-c1` | `late16-c1-q2` |

Only the right column sets `VLLM_ROCM_ML5_GFX1201_MOE_OVERLAP=1` and
`GPU_MAX_HW_QUEUES=2`. The four Burst c8/c16 rows keep their 1750
settings. Both late16 arms use the approved 19 layers and probabilistic
MTP3. They prime the same exact GDP widths before ready. Check the
per-rank log with the packet's strict `audit_warmup.py`. If prompt
lengths change, recheck `VLLM_ROCM_ML5_GFX1201_MX8_WARMUP_ROWS`.
Other input lengths may need additional warm-up entries.

## Runner gates

Use the pinned image, snapshot and extensions on r9700-box in the assigned
slot under the lease and lock. In a clean checkout run the following.

```bash
settings=$(python3 -B profiles/train/render.py --extensions "${ROW:?}") || exit 1
source /dev/stdin <<< "$settings"
printf '%q ' "${TRAIN_SERVE[@]}"
```

Use the rendered command unchanged. Keep prefix caching off and check the
queue setting on both workers. Before timings run the two-rank buffer
audit, jitter and missing-edge controls at M4 and M16 in `bench/proof.py`.
Require the 142-case state comparison to 1750 on each rank and review the
GDP and MQA output order with the one-input marker. The mixer o_proj and
merged MoE reductions both stay on main. No side stream exchange is valid.

For Mixed, require all 19 generated kernel bodies to match 1750 on
each rank. The post-fusion check rejects a shortcut that is missing,
unfused or unavailable at the marker. The wrapper saves its address on
the token for the consumer-side copy check.

Require AR parity in natural and forced modes on 16 prompts plus greedy
real-30 on/off, zero JIT after ready (including the sweep), no autotune,
prefix hits or preemption. Stop on the first failure. Compare three fresh
starts per arm with private caches, weighted temperature 0.7 and greedy
real-30. Report time to ready, replay and window timings, acceptance and
emission. See `quant/trunks/trains/20261224-0510-r97-VERIFY.md` for the verified c1 results.

## CPU checks

```bash
python3 -B tools/check_trunk.py
python3 -B tools/check_r97_0510.py
python3 -B tools/check_r97_startup.py
python3 -B tools/check_r97_warmup.py
```
