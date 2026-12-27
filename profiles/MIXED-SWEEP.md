# R9700 TP2 warm-up acceptance

Use the assigned r9700-box slot, the train's pinned image and model, fresh
per-start caches, one hardware queue, both TP ranks and the normal audit
harness. Keep the explicit `--no-enable-prefix-caching` argument.

Before timing, run Released c1 with the compact MTP3 proposal and packed
head, then both Released and Mixed AR parity servers with no MTP. Keep
the common warm-up flag on in all three. From ready check TP0 and TP1
separately. Require the GDP convolution completion line for each worker
and the MXFP8 GEMV line for each c1 proposal worker. On both AR arms
require the AR expert warm-up line for tiles 16/48 on both ranks.
Exercise M1–8 for GEMV and M1, 16, 17 and 48 for expert routing, using
direct probes where the server caps concurrency. Reject any runtime
`rdna_mxfp8_gemv_0`, `compact_sort_kernel_0` or `rdna_mxfp4_wmma_0`
compilation. Preserve the rank and signature on any miss.

1. Run the **entire** c1–c16 sweep on both `burst-c16` and
   `mixed-burst-c16` with fresh per-start caches. Start the audit
   immediately at ready, before any client priming. This server has capacity 16 and MTP2.
   The c8 and c16 rows share this configuration. The separate `mixed-c1`
   row is the four-sequence MTP3 profile. Check M1–16 there as well.
2. Compare the same Mixed model with and without load warm-up. For the
   control, copy the config and set `warmup_mx4: false` inside
   `additional-config.ml5_dense`. Record both hashes and keep all other
   settings fixed. Override the config path in the rendered command only
   for the control. Never edit the pinned files. The common metadata
   and routing warm-up stays on for both arms and all tiers via
   `VLLM_ROCM_ML5_GFX1201_JIT_WARMUP=1`.
3. For the enabled Burst arm require both ranks to log
   `R9700 Mixed warm-up complete: MX4 M=1..48, MX8 head M=1..48, eager M=1..128, skinny MX4 M=(129, 144)`
   before serving. On **every tier** require both ranks to log
   `R9700 prefill metadata and route warm-up complete (48 pointer variants)`.
   Also require `R9700 GDP conv warm-up complete` on every tier and
   `R9700 BF16 warm-up complete` on Released and late16. For Released
   verify that the log includes the 131072 by 3072 head shard.
   Confirm prefix caching is false. Record time to ready,
   peak memory and actual warm-up duration. Do the first sweep **before**
   any extra full-width client priming. Mark the audit offset right before
   the sweep and retain the complete server log.
4. Exercise every integer c below, including partially filled batches and
   drain. For c active requests, zero through two proposals per request
   produce the contiguous interval c through 3c. Include natural and
   forced rejection. Check the observed M values on both ranks. Use
   direct projection probes for widths missed by graph padding. Cover
   FP32 head M1–48 outside the forward context and eager M1–128.
   Exercise dense M129, M144, M1023, M1024 and M4096. Include mixed
   decode and prefill chunks with shifted length pointers, drain and
   both padding modes. With routing sharded across TP ranks, include
   M512 and M513 with a padding mask. The latter starts rank 1 at byte
   257. Exercise M512–544 to cover every rank 1 offset modulo 16. Check for `mx8_wmma_1201_0`, `_skinny_mx4`,
   `BuildPrefillChunkMetadataKernel` and `_route` on both ranks.
   Check `bf16_wmma_kernel_0` across M1–48 and eager M1–128. Include
   pure prefill and prefill mixed with speculative requests. Require no
   `_causal_conv1d_fwd_kernel` compiles on either rank. Preserve any
   missed specialization with its state and slot strides.
   If a route compile recurs, retain the rank, M, pointer alignment
   classes, scale type, dtypes and compile signature from the audit.
5. Compare raw BF16 W1, W2 and GDP outputs as bytes for identical input
   tensors and real packed weights across the two arms. Check deterministic
   reruns, FP32 head bytes and graph replays. Require matching greedy IDs and chosen
   logprobs, and natural plus forced parity versus Mixed AR. Keep the
   separate lossy quality gates.
6. Require zero new FlyDSL or Triton compiles on the enabled sweep and zero timed
   JIT or autotune events on all three fresh BetterBench starts. Preserve
   `server.jit1.json`, worker logs, dispatch counts, IDs and timings.
   Reject missing audit data. For comparative timing use the same disclosed
   excluded warm-up on both arms. Stop on a failed gate and retain the
   first failure.

| c | Verify M | c | Verify M |
| ---: | ---: | ---: | ---: |
| 1 | 1–3 | 9 | 9–27 |
| 2 | 2–6 | 10 | 10–30 |
| 3 | 3–9 | 11 | 11–33 |
| 4 | 4–12 | 12 | 12–36 |
| 5 | 5–15 | 13 | 13–39 |
| 6 | 6–18 | 14 | 14–42 |
| 7 | 7–21 | 15 | 15–45 |
| 8 | 8–24 | 16 | 16–48 |
