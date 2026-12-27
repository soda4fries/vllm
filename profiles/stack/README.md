# Intelbro verifier handoff, Dec 24

Use r97-trunk with profiles/stack/r97-1224.yaml, staged extensions from
the same image, the pinned snapshot and a separate empty cache for each arm.
Use the full checkout. The renderer validates pins before emitting Bash.
The following commands only check or render the stack.

```bash
python3 tools/check_r97_stack.py
python3 tools/check_r97_startup.py profiles/stack/r97-1224.yaml
python3 profiles/stack/render.py
python3 profiles/stack/render.py late16-c16-pair > /tmp/r97-stack-leg.sh
```

Source a rendered file in a fresh runner shell and use its STACK_SERVE array.
Keep the monitor active before warm-up. Use both ranks, native parity and
forced rejection, the queue buffer and jitter audit including negative controls,
zero post-ready compiles and three fresh starts. Use the shared measurement
guard with independent caches, stable device settings, at least 10 s drain
and baseline VRAM after teardown, and the 1% control drift limit.

C1 follows the served 2e6f08358a settings for all three tiers. The writer gave
73465bfad3 a GO in quant/s56-r97-c1/REPORT.md. Check PAIR_REDUCE on both
ranks. Its writer observed NaN payload differences and one void live control.
GDP_PANEL has no matching matrices on Released. The 869497d593 c16 pair
uses late16 with MTP2 and 49-640 warm-up. Released c16 uses Burst with
greedy gather off. The two rows share the 48-row queue path and the same
5e7ff55ee0 draft winner as c1. GREEDY_VERIFY and DRAFT_OVERLAP stay off.
