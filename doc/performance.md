# clipcl performance (P9)

Measurements of the CLIP / GeoCLIP / StreetCLIP inference stages on the
reference machine, and what they say about where the time goes and whether
the §3 budget holds. Harness: `tools/bench.c` (public API only) driven by
`tools/bench_sweep.sh`; every line of the raw sweep carries the AC state
and the load average (the repo convention: timings logged with power state
and loadavg).

Raw sweep: `doc/bench_sweep_2026-12-23.tsv`.

## Machine

- CPU: Intel Core i7-1165G7 @ 2.80 GHz (4 cores / 8 threads, Tiger Lake)
- GPU: Intel Iris Xe (TGL GT2), integrated (shared memory, 14399 MiB)
- OpenCL platforms present: Intel(R) OpenCL Graphics (NEO) with the Iris
  Xe; Portable Computing Language (PoCL 6.0) with the CPU
  (`cpu-skylake-avx512`); Clover and rusticl present but exposing **no
  device** by default — rusticl needs `RUSTICL_ENABLE=iris` to enumerate
  the Intel GPU here.
- Driver: i915/`xe` kernel driver, NEO from `compute-runtime`.

This is the same box hypersigma's P10 was measured on, so the machine
noise notes there apply here too (see *Noise note* below).

## Method

`clipcl-bench` builds a deterministic synthetic 512×504 photo (the same
size as the Kauai test image; throughput does not depend on the pixels,
preprocessing does, so the size is fixed), loads the pinned checkpoints
once, then times each stage for `--iters` runs after `--warmup` warm runs
and reports the median and best wall seconds plus the achieved GFLOP/s.
The GFLOP per iteration is fixed per stage (TODO §2/§3):

| stage | model | GFLOP / iter | what it times |
|---|---|---|---|
| image224  | CLIP ViT-L/14        | 160.0 | image embedding, 224 px |
| image336  | StreetCLIP ViT-L/14  | 350.0 | image embedding, 336 px |
| text5     | CLIP text tower      | 94.7  | 5 text prompts |
| geolocate | GeoCLIP              | 160.1 | vision + heads + 100k gallery top-5 |
| locenc    | GeoCLIP              | 37.75 | gallery build, fresh 2000-point CSV |

Per-kernel timing: `--kernel-profile` sets `CLIPCL_PROFILE_KERNELS`, which
creates the queue with `CL_QUEUE_PROFILING_ENABLE`, waits each launch's
event and accumulates the GPU time (START..END) per kernel name. Profiling
serialises the launches (a wait per kernel), so its wall time is slightly
inflated — only the kernel split is meaningful.

Unlike hypersigma's `hscl`, clipcl enqueues asynchronously and does **not**
`clFinish` after every launch: the profiled GPU total (374.5 ms for
image224) equals the wall time (377 ms) to within the profiling overhead,
so there is no per-launch serialisation tax to chase. The library
synchronises where it consumes device data (the blocking read/map helpers).

## Results

igpu runs: warmup 1, mains power (the cpu kernel profile below is a single
timed iteration, noted in its section). Median wall seconds and achieved
GFLOP/s (GFLOP per iteration ÷ median seconds).

### NEO / Iris Xe (igpu)

| stage      | fp32 s   | fp32 GFLOP/s | fp16 s   | fp16 GFLOP/s |
|------------|----------|--------------|----------|--------------|
| image224   | 0.3639   | 439.7        | 0.3431   | 466.4        |
| image336   | 0.7827   | 447.2        | 0.7396   | **473.2**    |
| text5      | 0.5278   | 179.5        | 0.5250   | 180.4        |
| geolocate  | 0.4003   | 400.0        | 0.3824   | 418.7        |
| locenc     | 0.1900   | 198.7        | 0.2160   | 174.7        |

Best configuration overall: **NEO, fp16, image336: 0.7396 s = 473.2
GFLOP/s**.

### Per-kernel split (NEO, image224, fp32, one timed run)

| kernel      | ms      | share | calls | GFLOP/s |
|-------------|---------|-------|-------|---------|
| gemm_big    | 304.7   | 81.4% | 145   | 510.4   |
| attention   | 61.8    | 16.5% | 24    | 105.1   |
| layernorm   | 5.9     | 1.6%  | 50    | 11.0    |
| gemm        | 1.0     | 0.3%  | 1     | 1.6     |
| unfold      | 0.6     | 0.2%  | 1     | —       |
| act / transpose2d / axpby | 0.5 | 0.1% | 3 | —    |
| **GPU total** | **374.5** | | **224** | **432.9** |

Wall time of the same run: 377 ms (profiled) / 364 ms (unprofiled median).
`gemm_big` — the ViT-L/14 projection, FFN and patch-embed GEMMs — is
**81% of the GPU time** and is the whole story: it sustains ~510 GFLOP/s
in fp32, and the overall 433 GFLOP/s is that rate pulled down by
`attention` (16.5% at 105 GFLOP/s) and `layernorm`.

### fp32 vs fp16 (igpu)

fp16 **is** faster on the iGPU: image224 466.4 vs 439.7 GFLOP/s (+6%),
image336 473.2 vs 447.2 (+6%). clipcl halves only the GEMM operand B
(the weights, `ocl_upload_weight`), so fp16 cuts weight traffic in half on
a bandwidth-bound integrated GPU. The gain is modest (~6%, not ~2x)
because the GEMMs are only partly bandwidth-bound and the activations stay
fp32 — see *Reading* below. (fp16 on the cpu profile is the opposite
trade: half storage costs more in conversion than it saves in bandwidth
when the "device" is the same cores doing the work — slower on the idle
reference server, and inside the noise on this contended box; see the
PoCL section.)

### PoCL / CPU (i7-1165G7)

The `cpu` profile runs the same stages on the PoCL CPU device
(`cpu-skylake-avx512`) with the device-adapted kernels — `gemm_cpu_t` /
`gemm_cpu_n` for the GEMMs and `attention_cpu` for attention (no local
memory, no barriers). A kernel profile of image224 fp32 (a quiet-moment
single run, 2.51 s wall) confirms `attention_cpu` is what dispatches
(24 calls, one per layer):

| kernel | ms | share | calls | GFLOP/s |
|---|---|---|---|---|
| gemm_cpu_t | 1560.6 | 62.3% | 145 | 99.5 |
| attention_cpu | 883.7 | 35.3% | 24 | 7.3 |
| layernorm | 56.2 | 2.2% | 50 | 1.1 |
| gemm_cpu_n | 3.9 | 0.2% | 1 | 79.2 |
| unfold / act / transpose2d / axpby | 1.1 | 0.0% | 5 | — |
| **TOTAL** | **2505.4** | | **224** | **64.7** |

The cpu path is GEMM-bound like the gpu one, but `attention_cpu` is a
larger share (35% against 16.5% on the iGPU) at 7.3 GFLOP/s — the
no-local-memory kernel beats the blocked one's 3 GFLOP/s by ~2.4x yet is
still far from the GEMM rate.

**These cpu numbers are contention-bound, not machine-bound — read them as
order-of-magnitude.** The PoCL cpu kernels use all four cores and compete
directly with the concurrent sessions on this box (the iGPU, a separate
resource, does not). The same image224 fp32 measurement came out 6.29 s
(sweep, loadavg 0.8 → 6.8), 3.87 s (re-run) and 2.51 s (the profile run)
within ten minutes — a ~2.5x spread. The recorded sweep
(`doc/bench_sweep_2026-12-23.tsv`, loadavg logged) is at the loaded end:
image224 fp32 6.29 s (25.5 GFLOP/s), image336 8.61 s (40.6), text5 1.52 s
(62.4), geolocate 3.93 s (40.7), locenc 0.86 s (43.7). For scale the
reference server (16 idle Zen2 cores, `cpu-haswell`, now unreachable) did
image224 fp32 in 0.83 s = 192 GFLOP/s. In short: tens of GFLOP/s on 4
contended cores, ~3–10x the iGPU; clean numbers need an idle machine.

**fp16 vs fp32 on the cpu is inconclusive here** — the sweep had fp16
faster (image224 3.53 vs 6.29 s), the re-run equal (3.82 vs 3.87 s), both
inside the noise. On the idle server fp16 was *slower* (158 vs 192
GFLOP/s): half-storage costs more in conversion than it saves in bandwidth
when the device is the same cores. The ordering on this box needs a quiet
window; it is not a property of the code.

## Reading — the §3 budget

§3 budgets *"about 160 GFLOP per image at 224 and 350 at 336, so well
under a second per image at 900 GFLOP/s"* on Iris Xe (NEO).

- **"Well under a second per image": met.** image224 fp32 0.364 s,
  image336 fp32 0.783 s (fp16 0.343 / 0.740 s). Every image stage is
  comfortably under a second.
- **"At 900 GFLOP/s": not met.** The best measured is 473 GFLOP/s (fp16
  image336) — about half the budgeted rate. The 900 GFLOP/s figure was
  optimistic for fp32/fp16 GEMM on this 4-core integrated GPU.

The gap decomposes cleanly, and it is almost entirely `gemm_big`:

1. `gemm_big` is 81% of the GPU time at ~510 GFLOP/s (fp32). Even with a
   free `attention` and `layernorm`, the image224 floor is
   160 GFLOP / 0.305 s = 525 GFLOP/s — still well under 900. Reaching 900
   overall needs `gemm_big` itself ~1.75x faster.
2. fp16 buys only +6%, so the GEMMs are **not** purely bandwidth-bound:
   halving the weight traffic moves the rate only slightly. The compute
   rate is capped by the fp32 FMA throughput of the iGPU at this
   arithmetic intensity.
3. The precision budget forbids the levers that would raise it. The
   goldens require block rel-L2 ≤ 1e-4 against the fp32 PyTorch references
   (TODO §6); native half2 accumulation over K = 768–3072 and int8/dp4a
   both err far above that, so the current "half storage, fp32
   accumulation" fp16 mode is already the precision-safe optimum.

In short: the latency half of the budget ("well under a second") holds on
this machine; the throughput half (900 GFLOP/s) does not, and cannot be
reached without either relaxing the golden tolerances (a product decision,
as in hypersigma P10b) or running on hardware with ~1.75x the fp32 GEMM
headroom. The code is portable; only the target number is hardware-bound.

## Noise note

The reference machine runs several concurrent agent sessions plus the
desktop; §4 asks for the power state and loadavg on every TSV line so the
numbers can be judged afterwards, and both are logged.

The two profiles are affected very differently:

- **igpu (NEO / Iris Xe) — stable.** The GPU is a separate resource from
  the contended cores. Through the igpu sweep the 1-minute loadavg sat at
  4–5 of 8 threads, yet the medians were tight (image224 fp32 median
  0.3639 s vs best 0.3634 s) and a little better than earlier single runs
  (0.387 → 0.364 s). Best-of-many is the stable statistic on this box;
  even it drifts ~10–20% between sessions.
- **cpu (PoCL) — contention-bound.** The cpu kernels take all four cores
  and compete with the sessions directly; the same image224 fp32 run
  spread ~2.5x in ten minutes (6.29 / 3.87 / 2.51 s, see the PoCL
  section). The cpu numbers are order-of-magnitude lower bounds, not
  precise timings.

## Correctness note: GeoCLIP top-k on PoCL

The `geolocate` and `locenc` stages exercise `clipcl_geoclip_predict`,
whose device `topk` read-back was found (P9) to intermittently corrupt one
output slot on PoCL — a deterministic float-garbage overwrite, not a lost
store (proved with a magic pre-fill), unreproducible in isolation and
never seen on the iGPU. It is fixed in `src/geoclip.c`: the device result
is validated against the kernel's invariants and, on any violation,
recomputed on the host from the intact softmax logits. The fallback only
ever runs on the corrupted cpu path (where the logits already sit in host
memory) and costs ~1 ms, so it does not move the numbers above. See
TODO.md for the full forensics.