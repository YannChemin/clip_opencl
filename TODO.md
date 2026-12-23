# clip_opencl: TODO

A native C + OpenCL port of CLIP ViT-L/14 (image and text encoders), of
GeoCLIP's image head and location encoder, and of StreetCLIP, as the
library `libclipcl`: GPS guesses for a photo (GeoCLIP) and zero-shot label
ranking (StreetCLIP, CLIP) without PyTorch, `transformers`, CUDA or Python
at run time. This is geovision TODO item 16.

The work plan is in Section 5. Each phase ends with its tests passing
against the PyTorch reference dumps of P0. Do not commit or push: the user
commits.

Status: **P0 done** (golden refs in `tests/ref/golden`). **P1 done**
(safetensors + torch-zip readers with bare-tensor support, SHA-256,
resumable fetch, pinned 24-artifact registry, fp16-on-load, CMake build +
`ctest` 5/5, all weights verified in `$HOME/models`). **P2 done**
(`src/kernels.cl`: GEMM family with `gemm_big`/CPU variants and a half-weight
program, LayerNorm, softmax, flash attention with a causal flag, unfold,
transpose, quick-GELU, RFF, top-k, L2-norm; `src/ocl_backend.c` device
selection + profiles; `src/ops.c` host wrappers + `CLIPCL_PROFILE_KERNELS`;
`test_kernels` checks every kernel against a double reference on igpu, forced
cpu and fp16 paths — `ctest` 6/6). **P3 done**
(`src/preprocess.c`: PIL-exact CLIP preprocessing — Pillow 11.1.0's
separable bicubic path ported bit-for-bit (support scaled by the downscale
factor, 1/2^22 fixed-point coefficients, uint8 rounding between passes),
centre crop fused into the passes, CLIP mean/std normalisation, HWC→CHW;
`tests/npy.h` minimal .npy reader; `test_preprocess` compares bit-exactly
against the six synthetic references of `tests/ref/synth`
(`make_synth.py`: upscale, RGBA alpha drop, identity ± crop, odd ratios)
and the four golden photos decoded with GDAL (test-side only, the library
stays decoder-free) — `ctest` 7/7). **P4 done**
(`src/vision.c`: the ViT-L/14 vision tower on the P2 kernels — patch-embed
conv, class token + position embeddings, 24 pre-norm blocks with the
in-place residual GEMMs and flash attention, post-layernorm, projection;
`transpose2d` gained an output offset for the class-token row; weights
half via `ocl_upload_weight` with precision=fp16; `test_vision` checks
blocks 0/11/23 (relative L2 ≤ 2.6e-05, tol 1e-4) and embeddings (cosine
1.000000, tol 0.9999/0.999 fp16) on all four photos, ~0.85 s/forward on
Iris Xe — `ctest` 8/8). **P5 done** (`src/tokenizer.c`: the BPE tokenizer
— vocab.json + merges.txt, byte-level, CLIP pre-tokenizing pattern,
lower/strip, truncation at CONTEXT−2, ASCII-exact with the fidelity
region of non-ASCII documented; `src/text.c`: the text tower —
`embed_rows` gather + position add, 12 pre-norm causal blocks (12 heads
of 64, MLP 3072), final layer norm, pooling at the end-token row via
the GEMM offset, projection; every Linear has a bias, unlike vision;
`test_text` checks the tokenizer exact (5 prompts + 5 synthetic cases:
truncation, contractions, digits, non-ASCII), blocks 0/5/11 (relative
L2 ≤ 1.5e-06, tol 1e-4) and embeddings (cosine 1.000000), ~0.12
s/forward — `ctest` 9/9). **P6 done** (`src/geoclip.h/.c`: the GeoCLIP
heads — image MLP 768→768 ReLU→512 on the CLIP embedding; location
encoder: host-side Equal Earth projection (double math), three capsules
σ=1/16/256, each the `rff` kernel (cat cos,sin of 2πVbᵀ, the stored b
[256,2] kept float, not a GEMM operand) → Linear 512→1024→1024→1024
ReLU → head 1024→512, the three summed through residual GEMMs;
gallery: encode + L2-normalise 100 000 points on the device with a
disk cache keyed by sha256(location-encoder weights + CSV);
geolocate: L2-normalise the image feature, GEMM with
alpha=exp(logit_scale), softmax, top-k; fp16 stores only the GEMM-B
weights as half, biases and the RFF b stay float; `test_geoclip`:
locenc(1000) raw relative L2 1.8e-4 (tolerance 5e-4, see §6: the
reference's torch-float32 Equal Earth differs from this port's double
projection by ~3 ULP, amplified by the σ=256 capsule's |b| ≤ 1022; a
float32 host projection measures no better, so the difference is the
reference's own EE, not the kernel chain — P2 checks rff and GEMM to
1e-5), normalised cosine 1.000000; image head on the four golden
embeddings relative L2 ≤ 1e-4; gallery cache write/read-back identical;
full 100 000-point gallery with top-5 indices identical in order and
max |dp| 6.5e-5 (tolerance 1e-3); fp16 image-head cosine 1.000000;
mutation (capsule sum → overwrite) caught at every level; the whole
test ~3 s — `ctest` 10/10).

**P7 StreetCLIP done** (2026-12-21): the new `wsrc` weight source
opens safetensors or torch zip by magic, so the P4/P5 towers load
StreetCLIP's `pytorch_model.bin` unchanged (same 592 HF CLIPModel
names as openai/clip-vit-large-patch14); `src/streetclip.c` composes
vision@336 (577 tokens), text, the BPE tokenizer and `logit_scale`
into the zero-shot rank (both embeddings L2-normalised,
`exp(logit_scale)` as the GEMM alpha, softmax + sort on the host in
double). Against the goldens of `tests/ref/make_streetclip_reference.py`
(pure torch; the card's two photos, widget labels verbatim): 336
preprocessing bit-exact through GDAL decode; vision blocks 0/11/23
relative L2 ≤ 1e-4; image and text embedding cosine 1.000000; label
ids exact; rank order identical on both photos, max |dp| 1.8e-6
(tolerance 1e-3); fp16: cosine 1.000000, rank order identical;
mutations (sort direction flipped, `exp(logit_scale)` dropped) caught;
test ~12 s — `ctest` 11/11. Licence CC-BY-NC-4.0 confirmed on the
card; stays optional (the test skips 77 without the weights).

**P8 Interfaces done** (2026-12-22): `include/clipcl.h` is the contract
— version pair and `CLIPCL_ABI_VERSION 0`, the status enum (`CLIPCL_OK`
… `CLIPCL_ERR_UNSUPPORTED`), the kinds `CLIPCL_CLIP_L14`,
`CLIPCL_STREETCLIP`, `CLIPCL_GEOCLIP`, context options (device,
profile, precision, verbose, progress and log callbacks), no global
state, `-fvisibility=hidden`. `src/api.c` implements the surface:
`clipcl_model_load` (dir NULL resolves the kind's folder under
`$CLIPCL_MODELS` or `$HOME/models`), `clipcl_image_embed` (HWC uint8,
RGB or RGBA, padded strides), `clipcl_text_embed`, `clipcl_rank`
(rank-aligned probabilities), `clipcl_gallery_build` (custom
"LAT,LON" CSVs through the disk cache) and
`clipcl_geolocate(model, …, top_k, out)`; `clipcl_models_fetch` wraps
the P1 downloader (confirm gate on the big files, offline honoured);
StreetCLIP gained the size-parameterised `clipcl_rank_model_load`
seam. `cli/clipcl.c`: `geolocate|rank|embed|info|fetch|selftest` with
`--json` (one full object per photo), `--profile`/`--precision`/
`--gallery`/`--top-k`/`--no-download`/`--yes`, GDAL decoding
command-side (the library stays decoder-free), MetaMonitor slot
`clipcl-<command>-<pid>`. `python/`: the `clipcl` module — ctypes
over the header, ABI check at import, numpy in and out: `Context`,
`Model`, `image_embed`, `text_embed`, `rank(img, labels)`,
`geolocate(img, top_k) -> [(lat, lon, p)]`, `gallery()`,
`fetch()`/`models_present()`/`list_devices()`; `pyproject.toml` and
13 pytest tests against the same goldens (all pass, streetclip and
photo sections skip when absent). `clipcl.pc`, `clipcl-config.cmake`
(target `clipcl::clipcl`; renamed `clipclConfig.cmake` in P10, below),
`doc/clipcl.1` and `doc/libclipcl.3`; the
install (bin, lib, header, .pc, cmake package, man pages) was
verified against a staging prefix with both a pkg-config and a
`find_package` consumer. `test_api` links the shared library and
checks the goldens end-to-end, the error matrix, fp16, RGBA and
padded-stride images, and the gallery cache round-trip in a hermetic
symlinked model dir — `ctest` 12/12.

**Test hermeticity fix** (2026-12-22, found by running the suite on a
second machine): `test_sha256`, `test_download` and `test_geoclip` wrote
their scratch files under a hard-coded `/tmp/opencode`, which only
exists on the development machine, so both failed `f != NULL`
elsewhere. `tests/test_util.h` gained `clipcl_test_tmp()` and
`clipcl_test_tmpdir()` ($TMPDIR else /tmp, the pid in the name, mode
0700, cleaned up); `test_download` now builds its source, destination
and `.corrupt` paths from one scratch dir. `ctest` 12/12 on both
machines after that.

**P9 Performance — done for this PC (the `dgpu`/rusticl column waits for
the server, below).** The harness is in place:
`tools/bench.c` (public API only, like the command, no GDAL: a
deterministic synthetic 512x504 photo; the stages `image224`,
`image336`, `text5`, `geolocate` and `locenc`; GFLOP per stage from
§2/§3 and the capsule widths of §2.4, 18.87 MFLOP per gallery point;
TSV out — stage, platform, device, profile, precision, iters, median,
best, gflops, GFLOP/s, model load s; `--stage/--iters/--warmup`,
`--device/--profile/--precision`, `--stages` (timestamps the progress
callbacks), `--kernel-profile` (turns on `CLIPCL_PROFILE_KERNELS` and
dumps the per-kernel table at the end); the `locenc` stage loads a
symlink-sealed copy of the geoclip folder made in the cwd, so the fresh
2000-point CSVs write their gallery caches there and never into
`~/models`). `tools/bench_sweep.sh` runs every stage as its own process
and logs the power state (upower, else the sysfs `online` flag, else
`?`) and the load average on every line, per §4; `CASES="label|profile|device"`
picks the backends. CMake target `clipcl-bench`, not installed.
`clipcl-bench` compiles warning-free.

Second machine, `yann@10.42.0.89` (`debiantest`: Ryzen 9 3950X 16c/32t,
31 GB, AMD Polaris10 through Mesa `rusticl` + PoCL `cpu-haswell`, Debian
13, kernel 6.12.122+deb13). Code rsynced to `~/dev/clip_opencl`,
weights to `~/models/{geoclip,streetclip}`; Release build, **zero
warnings**, **`ctest` 12/12** with `auto` picking `dgpu`/rusticl — so
the kernels, both towers, GeoCLIP and StreetCLIP are validated against
the P0 goldens on a second vendor and driver: geolocate Kauai top-5
lat/lon identical to the golden to 5 decimals, probabilities max
|delta| 6.5e-5 (tolerance 1e-3), StreetCLIP nagasaki rank order
identical (Japan 0.900283). `python/tests/clipcl_test.py`: **13
passed** (system python3, `CLIPCL_LIBRARY=build/libclipcl.so.0`,
`CLIPCL_TEST_KAUAI=/tmp/Kauai.png`).

Measured so far (dgpu, rusticl, fp32): `image224` median 0.2454 s =
**651.9 GFLOP/s**, model load 0.62 s, i.e. ~4 images/s end to end
single-stream. That one run is the only GPU number on that box: the
`sweep`'s `dgpu` cases took the machine down twice, hard — `last -x`
marks both sessions `crash`, `journalctl -b -1` stops mid-user-session
at 10:04:24 with no shutdown record, and the kernel journal is not
readable by this user (not in `adm`/`systemd-journal`, `sudo` needs a
password). `/tmp` there is a tmpfs, so the run's TSV was lost with the
reboot. Before blaming the port, check on that box:
`sudo journalctl -b -1 -k | tail -100`, `dmesg -T | grep -i amdgpu`
(resets, GPU hangs), whether the running GNOME/gdm session shares that
GPU with the bench, and the PSU headroom (`~/dev` already holds
`amdgpu-barco-mxrt8700-67d4-fix` and `amdgpu-fix-build` work for AMD
boards). Then re-run **one** dgpu case (`--stage image224 --iters 2`)
from a `setsid` shell writing into `$HOME`, never `/tmp`.

The `cpu` sweep (PoCL `cpu-haswell`, and it died partway when the box
went down) did get through six runs; from
`yann@10.42.0.89:~/clipcl_sweep_cpu.tsv`:

| stage | precision | median s | GFLOP/s |
|---|---|---|---|
| image224 | fp32 | 0.8330 | 192.1 |
| image336 | fp32 | FAILED | |
| text5 | fp32 | 0.5272 | 179.7 |
| geolocate | fp32 | 1.0370 | 154.4 |
| locenc | fp32 | FAILED | |
| image224 | fp16 | 1.0135 | 157.9 |

So: ~1.2 images/s single-stream on 16 Zen2 cores, ~0.5 s for five text
prompts, and fp16 **slower** on the CPU (157.9 against 192.1 GFLOP/s),
the same way hypersigma saw it on iGPU — half storage costs more in
conversion than it saves in bandwidth there. A second dgpu run agrees
with the first: `image224` fp32 median 0.2533 s = **631.7 GFLOP/s**
(cold model load 3.09 s, warm 0.62 s). Both harness problems the sweep
showed are now understood:

- the mangled `label` column came from POSIX `sh` having no `local`:
  `run_case`'s `label=$1` wrote the caller's loop variable, so labels
  grew into `cpu-fp32-image224-fp32-image336-...`. Parameters renamed
  inside `run_case`; checked with `BENCH=/bin/echo CASES="a|auto|
  b|cpu|haswell" sh tools/bench_sweep.sh`.
- `locenc` failed because the sealed geoclip folder lacked
  `coordinates_100K.csv`: `clipcl_model_load(GEOCLIP, dir)` resolves the
  default gallery at load. Sealed folder now symlinks it too, and the
  stage runs: **fresh 2000-point gallery in 0.229 s on the cpu profile
  (165 GFLOP/s)**, model load 0.43 s.
- **`image336` (StreetCLIP, 577 tokens): not a hang here, and the CPU
  path no longer uses the blocked kernel at all.** On this PC the `cpu`
  profile completes the stage in 12.5–15.5 s — slow, not stuck — with
  the blocked flash-attention kernel at 3 GFLOP/s against 105 for the
  GEMMs (kernel profile: attention 8.3 s of the 12.7 s per image, 2.8
  GFLOP/s at 224 px too). The server's "no output in 240 s" remains
  unexplained — the box has been unreachable (no ping, no SSH) since
  2026-12-22 — as do the two dgpu crashes; both still point at the
  577-token path: check `sudo journalctl -b -1 -k` and `dmesg -T |
  grep -i amdgpu` there when it returns. The CPU path now runs
  `attention_cpu` (below), which has no local memory and no barriers,
  so neither a slow blocked kernel nor a barrier deadlock can account
  for the server behaviour any more. Nothing here touches the P6/P7
  numbers, all of which were taken on the iGPU.

**Device adaptation (2026-12-23, user: "the OpenCL code should be able
to adapt to the GPU types").** The backend already adapted GEMM
(`gemm_cpu_t`/`gemm_cpu_n` for `arch == cpu`) and memory staging (host
pointers for cpu/igpu, pinned staging for egpu); attention was the last
GPU-shaped kernel in the hot path. Two changes:

- The blocked `attention` kernel now computes each row's exponentials
  once (`e[AB][AB+1]` local array; was per output column: 16x the libm
  calls). A/B on Iris Xe/NEO, fp32, 5 iters: image224 attention
  3.00 → 2.60 ms/call (90.3 → 104.2 GFLOP/s), image336 13.72 → 11.91
  (99.4 → 114.5), end to end 0.3925 → 0.3869 s and 0.8552 → 0.8114 s.
  Same values, same order — bit-identical output.
- New `attention_cpu`: one work-item per (query, head), no `__local`,
  no barriers — the `gemm_cpu_*` rationale applies (PoCL runs
  local-memory work-groups at ~1 % of peak). Same online softmax (keys
  in order, rescale on a new maximum), same causal/kmask/zero-output
  semantics; `ops_attention` dispatches on `arch` and the kernel profile
  names it `attention_cpu`. `test_kernels` now runs two attention cases
  in its forced-CPU section (257 non-causal, 77 causal) against the
  double reference; a host simulation of the kernel agreed to ~1e-7.
  Tests also take `$CLIPCL_TEST_DEVICE` (the `ocl_init` selector), so a
  CPU-only validation run never touches the GPU.

**Resolved: intermittent garbage in the GeoCLIP top-k read-back on
PoCL.** A pocl-forced `ctest` used to segfault in `clipcl_geolocate`,
indexing `coords` by an `idxs` value outside `0..ng-1` (the `idxs`
buffer is 20 fresh bytes per predict, filled by the `topk` kernel, read
back through `ocl_read`). Everything deterministic was ruled out: the
`topk` kernel is barrier-correct and always writes valid indices when
`n >= k`; `gemm_cpu_t`/`attention_cpu` are bounds-audited; the queue is
in-order; and the first theory — PoCL handing a `CL_MEM_ALLOC_HOST_PTR`
map back before pending kernel writes land — did not reproduce (a
300-round async-fill→map microbenchmark, zero mismatches), nor did the
per-call `clFinish` in `ocl_read`/`ocl_write`. The decisive experiment
was a magic pre-fill: both topk outputs filled with `0x4D5A4D5A` by a
raw map-write before topk launches. When the guard fired the magic was
**gone** — the bad slot held deterministic fresh data (e.g. idx
`1038166501`, byte-identical across runs), and the four valid
(idx, prob) pairs were byte-identical across runs too. So it is **not**
a lost store (the magic would survive) and **not** a read-back swap
(probs stay normal): PoCL overwrites exactly one of the k output slots
with deterministic float garbage in a timing-dependent window, while
the `d_logits` topk reads (the softmax probabilities) stays intact. It
does not reproduce in isolation (verbatim topk, and a gemm+softmax+topk
sequence, 20000 rounds each — clean); iGPU/NEO never shows it, and
profiled runs (`clFinish` per kernel) never crash. **Fix (`geoclip.c`):*
*`clipcl_geoclip_predict` now validates the device result against the
kernel's invariants (`geo_topk_ok`: index in `0..ng-1`, no duplicate,
prob in `[0,1]` rejecting NaN, non-increasing) and on any violation
recomputes the top-k on the host from the intact `d_logits`
(`geo_host_topk` — value descending, ties by smaller index, the same
order torch.topk gives). `CLIPCL_TOPK_DEBUG=1` logs each fallback. The
gpu path validates clean and keeps the 20-byte read-back; the fallback
only ever runs on the corrupted cpu path, where `d_logits` already sits
in host memory. The `clipcl_geolocate`/`clipcl_rank` bounds guards stay
as defence in depth.

P9 status (2026-12-23): the sweeps, the kernel profiles and
`doc/performance.md` (+ the raw `doc/bench_sweep_2026-12-23.tsv`) are
done for this PC; only the `dgpu`/rusticl column waits for the server to
come back (above). Tables and the full reading are in `doc/performance.md`.

- **Top-k fix confirmed.** A 12-run pocl-forced `test_api` loop with
  `CLIPCL_TOPK_DEBUG=1` (`/tmp/opencode/api_fix_summary.txt`): 12/12
  `test_api: OK`, and the host fallback fired on exactly 3 runs (all
  `ng=1000 k=5`, the `m_geo2` custom-gallery predict) — the ~25% rate at
  which the corruption had been firing, each caught and recomputed
  correctly. pocl-forced `ctest` back to **12/12** (193.8 s). The
  corruption rate is unchanged; the fix makes it transparent.
- **igpu (NEO / Iris Xe) sweep — no regression, better than before:**
  image224 fp32 0.3639 s = 439.7 GFLOP/s, image336 0.7827 s = 447.2;
  fp16 0.3431 / 0.7396 s = 466.4 / 473.2 GFLOP/s (fp16 is *faster* on the
  iGPU, +6%: halved weight traffic on a bandwidth-bound integrated GPU).
  Kernel profile of image224 fp32: `gemm_big` 304.7 ms = 81.4% at 510
  GFLOP/s, `attention` 61.8 ms = 16.5% at 105 (exp hoist), `layernorm`
  5.9 ms; GPU total 374.5 ms ≈ the 377 ms wall (async enqueue, no
  per-launch tax). §3 "well under a second" holds; the 900 GFLOP/s figure
  does not (best 473) — the gap is `gemm_big`'s fp32 rate, decomposed in
  the doc.
- **cpu (PoCL) sweep — and a device-selection trap found and fixed.**
  `--profile cpu` selects the *kernel strategy*, not the device: with an
  empty `--device` the default is the first GPU that builds (man page),
  so the sweep's `cpu|cpu|` case timed the cpu kernels **on the Iris Xe**
  (platform column read "Intel Graphics"; ~2.5x too fast). The harness
  default now pins `--device pocl` for the cpu case (`bench_sweep.sh`),
  and the cpu sweep was rerun that way. The numbers are contention-bound
  (this 4-core box runs concurrent sessions; the same image224 fp32 run
  came out 6.29 / 3.87 / 2.51 s within ten minutes), so they are recorded
  as order-of-magnitude in the doc, with the kernel split
  (`gemm_cpu_t` 62% at 99.5, `attention_cpu` 35% at 7.3 GFLOP/s — the cpu
  dispatch confirmed). fp16-vs-fp32 on the cpu is inconclusive here
  (inside the noise); on the idle server it was slower.
- The library improvement proposed above has now been **made**
  (2026-12-23, user go-ahead): a forced `--profile cpu` prefers a CPU
  device when no `--device` is given (`prefer_cpu` in `ocl_init` →
  stable-partition of the CPU devices to the front in
  `list_candidates`), so the profile matches the obvious intent. GPU
  stays the default for every other profile; on a machine with no GPU it
  is a no-op (no CPU device, falls back to the GPU); an explicit
  `--device`/`P:D` always wins. Man page updated (`--device`,
  `CLIPCL_PROFILE`). `ctest` 12/12, clang-format clean. The
  `bench_sweep.sh` `--device pocl` pin stays valid (now belt-and-braces).

Local: `ctest` 12/12 (auto/igpu) and 12/12 (pocl-forced); the 13 pytest
tests pass; `tools/bench.c`, `tools/bench_sweep.sh` and the touched
sources are clang-format clean (the pre-existing P1 test sources are
still unformatted on purpose). No commits: the user commits.
Next: **P10** (in progress, below; the `dgpu`/rusticl sweep column
folds in when the server returns).

**P10 done** (four packages, symbols, lintian clean, real schroot
install test — below), **P11 done** (geovision's GeoCLIP and StreetCLIP
run through python3-clipcl — below), and the **matchcl follow-up**
(geovision's RoMa path off PyTorch; the global-search gap waits for a
matching_opencl phase — below).

**P10 Packaging — in progress (2026-12-23).** The `debian/` tree
mirrors `~/dev/hypersigma_opencl/debian` (same four-package shape,
CMake + debhelper-compat 13 + `--with python3`, `Testsuite:
autopkgtest`, Unlicense), minus the GRASS-specific pieces (no
`GRASS_PREFIX` logic, no `grass:Depends`, no RUNPATH overrides). The
14 tracked files:

- `control`: `libclipcl0` (libs, Multi-Arch same, Recommends
  `intel-opencl-icd | mesa-opencl-icd | pocl-opencl-icd |
  opencl-icd`), `libclipcl-dev` (libdevel, same, depends
  `libclipcl0 (= ${binary:Version})`), `clipcl` (science, foreign),
  `python3-clipcl` (python, **all** — the module is pure ctypes over
  the installed library, no C build, so no `python3-dev` build-dep).
  Build-Depends: debhelper-compat (= 13), cmake, ocl-icd-opencl-dev |
  opencl-dev, opencl-c-headers, libgdal-dev, libcurl4-gnutls-dev |
  libcurl-dev, pkgconf, dh-python, python3-all, python3-numpy.
  Standards-Version 4.7.2, Rules-Requires-Root: no.
- `rules`: `dh $@ --buildsystem=cmake --with python3`;
  `override_dh_auto_test` loads the freshly built library through the
  module's `CLIPCL_LIBRARY` env var (the same hook hypersigma uses)
  and prints the version + ABI — passes at build time
  (`clipcl 0.1.0 ABI 0`). No OpenCL device needed to build.
- `libclipcl0.symbols`: the 26 exported `clipcl_*` symbols, all
  `@Base 0.1.0` (generated with `dpkg-gensymbols -e` against
  `build/libclipcl.so.0.1.0`) plus `* Build-Depends-Package:
  libclipcl-dev`; the build's `dh_makeshlibs` accepts it without a
  mismatch warning.
- The four `.install` files use `usr/lib/*/` globs: in a Debian build
  `GNUInstallDirs` resolves to the multiarch libdir
  (`lib/x86_64-linux-gnu`) — confirmed from hypersigma's Debian-build
  cache and `dpkg -L libhscl0`. `python3-clipcl.install` installs
  `python/clipcl` into `usr/lib/python3/dist-packages/`; `dh_python3`
  strips bytecode (hypersigma's package ships `.py` only; ours does
  too, verified in the built `.deb`).
- `tests/`: four autopkgtests, all on PoCL (the testbed has no GPU)
  and all weights-less (checkpoints are **not** packaged — `selftest`
  SKIPs missing-model checks, the pytest suite skips what needs
  them): a superficial CLI test (`clipcl --version && clipcl info
  --json && clipcl selftest`), `python-module` (runs
  `$OLDPWD/python/tests` from `$AUTOPKGTEST_TMP` against the
  installed module), and `c-program` / `cmake-program` against
  `libclipcl-dev` (`pkg-config --cflags --libs clipcl` and
  `find_package(clipcl 0.1 REQUIRED)` / `clipcl::clipcl`). The last
  two are scripts, not `Test-Command`s: autopkgtest's control parser
  takes the `#` of an inline `#include` for a comment and cuts the
  command there (the hypersigma lesson). The weights-less behaviour
  was verified on this PC before packaging (empty `CLIPCL_MODELS`):
  CLI exits 0 with `selftest: OK`, pytest **9 passed, 4 skipped**.
- `changelog` `clipcl (0.1.0) unstable; urgency=medium` (initial
  release), `source/format` `3.0 (native)`, `copyright` Unlicense
  with a Comment that the checkpoints (OpenAI CLIP, GeoCLIP MIT,
  StreetCLIP CC-BY-NC-4.0) are fetched on first use and never
  shipped.

`dpkg-buildpackage -us -uc -b` → **exit 0**: the four `.deb`s plus
automatic `-dbgsym` companions, `.changes` and `.buildinfo`, in
`/home/yann/dev/` (outside the repo). Package contents verified:
`libclipcl0` ships `libclipcl.so.0.1.0` + the SONAME symlink under
`/usr/lib/x86_64-linux-gnu/`; `libclipcl-dev` the header, `clipcl.pc`,
the four `cmake/clipcl` files, man 3 and the linker `.so`; `clipcl`
the binary + man 1. Resolved Depends are right: `clipcl` →
`libclipcl0 (>= 0.1.0)`, `libgdal36`; `libclipcl0` →
`libcurl3t64-gnutls`, `ocl-icd-libopencl1 | libopencl1`. The only
build noise is the benign `libc6` usr-is-merged shlibdeps diversion
notice and the standard unused-`CMAKE_EXPORT_NO_PACKAGE_REGISTRY`
CMake note.

**Lintian gate — clean (2026-12-23).** Both findings fixed:

- The `clipcl` stanza's description wrapped a line starting ` ...).`
  (policy 5.6.13 allows only a bare ` .` paragraph separator); the
  paragraph is re-wrapped, text unchanged.
- `typo-in-manual-page lon long` (`doc/clipcl.1`'s "(lat, lon)" —
  longitude, a false positive) is overridden in the new
  `debian/clipcl.lintian-overrides` with the same pattern gmtsar-
  core, netcdf-bin, nco, liburi-perl and libimage-exiftool-perl use
  for this tag: `typo-in-manual-page lon long [usr/share/man/man1/*]`.
  Lesson recorded the hard way: lintian glob-matches the override
  pattern against the whole hint context, `info [file:line]`, so a
  bare `lon long` pattern never matches (it surfaced as
  `mismatched-override` + "1 unused override"); confirmed with
  `match_glob` from `Lintian::Util` before rebuilding. And the
  override's comment goes through spellintian
  (`spelling-in-override-comment`), so the comment must not contain
  the word "lon" either.

`lintian -I --pedantic` on the `.changes` is silent (exit 0), and
each of the four real packages is clean individually. The two
automatic `-dbgsym` companions carry the universal
`cannot-check-whether-usr-share-doc-symlink-points-to-foreign-
package` info tag when lintian is pointed at them directly — the
same tag hypersigma's dbgsyms show — and it does not surface through
the `.changes` gate. Symbols still accepted at build time; the
build-time ABI check still prints `clipcl 0.1.0 ABI 0`.

**Install-layout test — found and fixed a real bug (2026-12-23).**
While the formal chroot install test waits on tooling, the four
`.deb`s were extracted the way `dpkg -i` would (`dpkg-deb -x`;
layout verified file by file against the `.install` lists) and
everything was run from the extracted tree: `clipcl selftest` OK;
the installed-layout Python module imports and its pytest suite
passes (9 passed, 4 skipped); a C program builds against
`libclipcl-dev` through `pkg-config --define-variable=prefix=...`;
the CMake consumer builds through `find_package`. The CMake consumer
**failed on `find_package(clipcl 0.1 REQUIRED)`**: the package
installed `clipcl-config.cmake` (lowercase form) beside
`clipclConfigVersion.cmake` (canonical form), and CMake derives the
version-file name from the config file's naming scheme, so the
version check read "version: unknown" and rejected the package —
reproduced and isolated with three pairing experiments plus the
version file in isolation (`COMPATIBLE=TRUE`, so the version file
itself was fine). The P8 verification used an unversioned
`find_package`, which never reads the version file, which is why it
passed then. Fixed in `CMakeLists.txt` and `cmake/`: the config is
generated and installed as the canonical `clipclConfig.cmake` beside
`clipclConfigVersion.cmake` — the pair hypersigma ships. After the
fix, from a fresh extraction: versioned **and** unversioned
`find_package` both configure, build and run
(`libclipcl 0.1.0, ABI 0`); CLI, Python and pkg-config checks all
pass. `debian/tests/cmake-program` requests `clipcl 0.1`, so this
bug would have failed the autopkgtest on a clean testbed.

**Formal install test — passed (2026-12-23).** The tooling was built
on this PC (none of it was present before): `debootstrap` trixie into
`/srv/chroot/clipcl-test` plus a `[clipcl-test]` stanza in
`/etc/schroot/schroot.conf`, then real `autopkgtest` from the repo
against the schroot backend (`autopkgtest
../clipcl_0.1.0_amd64.changes -- schroot clipcl-test`). Four
schroot lessons, each one costing a debugging round:

- Omitting `type=` defaults to `plain`: no setup scripts run (no
  `/proc`, no `/home` bind — the "Failed to change to directory" cwd
  error) and no union facet, so `union-type` fell through to the
  userdata key validator ("not a permitted name"). Fixed with
  `type=directory`.
- `union-type=overlayfs` fails at mount time: the kernel registers
  overlayfs as `overlay`, and schroot's `10mount` passes the value
  verbatim to `mount -t` ("unknown filesystem type 'overlayfs'");
  its `overlayfs` branch also omits the mandatory `workdir`. The
  correct value is `union-type=overlay` (accepted by the union
  facet; `10mount`'s `overlay` branch creates `upper/` + `work/`).
  Host is ext4, so kernel overlayfs works.
- With `union-type` set, sessions are overlay-ephemeral: apt state
  and installs are discarded between sessions, so update + install +
  tests must live in one session — exactly what
  `autopkgtest-virt-schroot` does (it aborts only for
  `type=directory` without a union-type).
- `root-users=yann` plus the setuid schroot binary means
  `schroot --user=root` yields a root session without sudo; the
  autopkgtest backend keys its `root-on-testbed` capability off the
  same setting.

**autopkgtest results.** Run 1: `command1`, `c-program`,
`cmake-program` PASS; `python-module` FAIL (exit 1). Cause:
`_kauai()`/`_nagasaki()` in `python/tests/clipcl_test.py` imported
PIL *before* the "photo missing → skip" check, and the testbed has
no python3-pil (it is in no Depends) → `ModuleNotFoundError`
instead of a skip. Fixed: check the file first, then import PIL
under `try/except ImportError → None`. Host behaviour unchanged
(PIL present there): 13/13 pass. Run 2: **all four PASS**
(`command1` superficial, `python-module`, `c-program`,
`cmake-program`). `cmake-program` requests `clipcl 0.1`, so the
canonical-config fix is confirmed on a pristine testbed too. The
testbed runs as root with `HOME=/root`, so no weights/photos are
visible and the model checks skip as designed.

**Host install (bonus — the real dpkg).** The first
`sudo apt install ./…deb` errored with "Unsatisfied dependencies:
clipcl : Depends: libclipcl0 (>= 0.1.0) but it is not installed" —
not a packaging problem: `dpkg.log` shows all four reached `status
installed`, then the transaction was interrupted inside the man-db
trigger (`trigproc man-db` → `half-configured`, log ends there),
leaving the system in a broken state that apt then refused to build
on. `sudo apt install --fix-broken` (with the four local debs)
completed cleanly: all four `Setting up`, both triggers processed.
The "_apt couldn't access the file, download performed unsandboxed
as root" notice is benign (local debs outside a repo). Verified
post-install: `clipcl 0.1.0 (libclipcl ABI 0)`; `clipcl info`
auto-selects **igpu** on the Iris Xe and finds all weights (clip
3/3, geoclip 5/5, streetclip 3/3); the Python module imports and
lists both OpenCL platforms; `python3-clipcl`'s postinst bytecompile
ran (pycache on disk, not in the package, per `dh_python3` design);
dpkg state all `ii`.

**P10 gate — complete:** four packages, symbols file, autopkgtest
(4/4 on a pristine trixie schroot), lintian `-I --pedantic` clean,
schroot install test. Uncommitted with this record:
`python/tests/clipcl_test.py` (the PIL-skip fix). Next: **P11**
(geovision integration) — the only phase left.

**`.gitignore` rewrite + untrack (2026-12-23, committed `9ab0ea5`).**
The first packaging commit had swept in 427 build artifacts: the
whole `obj-x86_64-linux-gnu/` CMake tree, `debian/tmp/`, the four
`debian/<pkg>/` staging trees, `debian/.debhelper/`, `debian/files`,
`*.substvars` and `*.debhelper`. `.gitignore` now mirrors
hypersigma's, closing the gaps hypersigma itself has
(`debian/*.debhelper`, `debian/*.debhelper.log`), and adds
`/obj-*/`, `*.o`, `*.so*`, `*.deb`/`*.changes`/`*.buildinfo` and the
clipcl weight extensions `*.safetensors`, `*.pth`, `*.bin`, `*.part`
(exactly what `clipcl fetch` writes, including the `.part` resume
temp of `src/download.c`). The staged files were untracked with
`git rm -r --cached` (disk untouched); `debian/` now tracks exactly
the 14 real files above.

**P11 Geovision integration — done (2026-12-23, item 16).** The
changes live in `~/dev/MCP_geovision` — which is **not a git
repository** (no `.git`), so this TODO commit is the only record:

- `src/geovision/models.py`: `geoclip_predict` and `streetclip_rank`
  run through `python3-clipcl` — detection is a guarded
  `import clipcl` (the geovision venv has
  `include-system-site-packages = true`, so the system package is
  visible), PIL → HWC uint8 numpy, `Model.geolocate` / `Model.rank`,
  and the `(Context, Model)` pair cached per process (the GPS gallery
  stays on the library's disk cache). The output dicts keep shape and
  rounding (candidates lat/lon 5, p 4; ranking top 10, p 4), so
  `report.py` and the MCP server are untouched. `status()` reports
  each kind via `_clipcl_kind_status` (module version, weights
  `present/total`, advice naming the clipcl package); the
  transformers / `~/dev/geo-clip` / clip-folder machinery is gone
  (`_geoclip_src`, `_clip_candidates`, `_clip_check`, `_clip_dir`,
  `_clip_rejected`, `_geoclip_advice`, `_hf_cached`, `HF_CACHE`,
  `CLIP_REPO`, the two torch globals, and the now-unused
  `os`/`sys`/`importlib` imports). `KNOWN_WEIGHTS` gained the
  `geoclip` and `streetclip` entries ("clipcl (package,
  ~/dev/clip_opencl; geovision calls it)"), so `inventory()` lists
  them like flairhub/hypersigma.
- `tests/conftest.py`: `TORCH_PATHS` drops `models.geoclip_predict`
  and `models.streetclip_rank` — only `match._roma`/`match._roma_pairs`
  remain (item 15, matchcl). `test_no_pytorch_at_run_time` asserts
  the set exactly, so the drop was mandatory; its docstring followed.
- `tests/geovision_test.py`: three fake-`clipcl`-module tests
  (`monkeypatch.setitem(sys.modules, "clipcl", fake)`): the geoclip
  ok-shape on the Kauai goldens plus the per-process cache check, the
  streetclip top-10 ranking, and the unavailable path (weights
  missing, then the module blocked entirely — no model may load).

Verification: the suite runs **55/55** with torch, transformers and
geoclip blocked for the whole run; `ruff format` clean on the three
touched files (the six `ruff check` findings are pre-existing,
outside this diff). On this PC with the real installed packages:
Kauai top-5 — order and coordinates identical to the goldens,
probabilities within 1e-3 (the fifth, 0.0526 against 0.0527 rounded,
is inside the §6 tolerance); Nagasaki — Japan first at 0.9003;
`status()` ready for both kinds (clipcl 0.1.0, weights 5/5 and 3/3);
`inventory()` lists both.

Item 16 is done. Item 19 (no PyTorch at run time) waited only on
`match._roma` — that last step follows, with one design gap found on
the way.

**matchcl integration — geovision side done, the search waits for
matching_opencl (2026-12-23, items 15 and 19).** `matchcl` 0.1.0
(CLI + library) installed with all weights present (selftest 11/11);
`python3-matchcl` — the module geovision imports, like `python3-clipcl`
— was built but is not installed yet (the user's sudo). The geovision
changes live in `~/dev/MCP_geovision` (not a git repository):

- `src/geovision/match.py`: the PyTorch RoMa path (`_roma`, torch on
  the CPU from ~/dev/RoMa) is gone — item 19's last runtime path.
  `_roma_pairs` now runs RoMa through `python3-matchcl`: guarded
  import, `weights_status("roma")` check (nothing fetched at run
  time), the `(Context, Matcher)` pair cached per process
  (`verbose=0`), the content-hash npz cache kept, and `matchcl.Error`
  mapped to `RuntimeError` so `locate()` keeps reporting a structured
  failure (with install advice on the `ImportError` path).
- **The size gap (why this is not a straight swap):** matchcl matches
  same-size images cell for cell — every run call, every matcher (the
  GRASS addon's common-region design, ported standalone) — while
  `locate()` pins a chip inside a larger reference: a global search.
  Measured on this PC (igpu): ~9 s per match flat regardless of input
  size (RoMa's DINOv2 coarse pass runs at a fixed 3×560×560,
  `roma.c`), the matcher pins its tile size at the first run, so a
  sliding-window search is dead at that cost. The user chose to build
  the search in matching_opencl first (its TODO already sketches a
  coarse downsampled pass). Until then `_roma_pairs` pre-checks
  `q.shape == r.shape` and fails with the crop advice
  (`gdal_translate -projwin`); same-size pairs work end to end. When
  matchcl grows a search mode, geovision plugs into it in one branch.
- `models.py`: `KNOWN_WEIGHTS` "roma" now names matchcl (package,
  ~/dev/matching_opencl; geovision calls it); the `_COREG`
  "(a standalone matchcl library is planned)" parenthetical became
  "(or the matchcl package)" for the matchers geovision does not call
  yet. `mcp_server.py`: the `locate_in_reference` method description
  names the same-size constraint.
- Tests: `conftest.TORCH_PATHS` emptied (item 19 achieved;
  `test_no_pytorch_at_run_time` keeps it empty); four new tests — the
  fake-module pair test (shape, per-process cache, content cache), the
  size-mismatch pre-check (no model loads), the unavailable path
  (weights missing; module absent), and the real end-to-end (a region
  matched with itself at two geolocations, the 3 m offset reported;
  skips without the module or the weights).

Verification: the suite runs **59/59** with torch blocked and the
module on `PYTHONPATH` (the extracted deb, since `python3-matchcl` is
not installed); without it the real test skips and the suite stays
green. The installed debs are one generation behind the matching_opencl
source (the Dec 22 doubles change; `MATCHCL_ABI_VERSION` still 1 — a
latent mismatch worth bumping there); the geovision wiring is identical
across both generations. `ruff format` clean; the 9 `ruff check`
findings in the touched files are pre-existing, outside the diff.

Next: the matching_opencl search phase (the user's repo and plan);
then geovision's one branch, and the `python3-matchcl` install.

## 0. Scope

- **A. CLIP ViT-L/14 image encoder**, 224 px (openai) and 336 px
  (StreetCLIP): image embedding (768).
- **B. CLIP text encoder** (12 layers, 768 wide, 77 tokens): text
  embedding (768), for zero-shot ranking.
- **C. GeoCLIP**: image MLP on the CLIP embedding, location encoder, the
  100 000-point GPS gallery encoded once and cached on disk, top-k GPS
  guesses with probabilities; optional user gallery (`--gallery file.csv`,
  for example places from `~/GISDATA`).
- **D. StreetCLIP**: CLIP ViT-L/14-336 weights fine-tuned for
  geolocation; rank labels (countries, regions, scene types) for a photo.

Out of scope: training.

Deliverables, as yolocl / sam3cl 0.2.0 (library first):

- `libclipcl.so.0`, header `include/clipcl.h` (`libclipcl-dev`,
  pkg-config `clipcl`, CMake `clipcl::clipcl`);
- command `clipcl` (`clipcl geolocate`, `clipcl rank`, `clipcl embed`,
  `clipcl info`, `clipcl fetch`, `clipcl selftest`), `--json`;
- Python module `clipcl` (`python3-clipcl`): ctypes, numpy in/out;
- Debian packages `libclipcl0`, `libclipcl-dev`, `clipcl`,
  `python3-clipcl`, with the full construct of
  `~/dev/delineate_opencl/TODO.md` Section 6;
- weights fetched on the first run into `$HOME/models/geoclip/` and
  `$HOME/models/streetclip/` (sizes printed, asked first).

**Independence from geovision.** `clipcl` is a standalone tool, installed
by the user before geovision can use it. geovision only detects it
(`clipcl info --json`, `import clipcl`) and calls it; it never builds,
installs or downloads anything for it.

## 1. Sources & local files

| What | Where | Notes |
|---|---|---|
| GeoCLIP source | `~/dev/geo-clip` | commit 38cf5e3 (17 Nov 2026), MIT |
| GeoCLIP heads | `geoclip/model/weights/{image_encoder_mlp_weights.pth (3.9 MB), location_encoder_weights.pth (38 MB), logit_scale_weights.pth}` | torch zip format |
| GPS gallery | `geoclip/model/gps_gallery/coordinates_100K.csv` | `LAT,LON`, 100 000 rows |
| CLIP ViT-L/14 | `~/dev/clip-vit-large-patch14` (`model.safetensors` 1.7 GB, `vocab.json`, `merges.txt`, `preprocessor_config.json`) | openai/clip-vit-large-patch14, MIT; link or copy into `~/models/geoclip/clip-vit-large-patch14` |
| Text-encoder-only file | `~/models/geoclip/ViT-L-14-GmP-ft-TE-only-HF-format.safetensors` | no vision tower: **not usable** for GeoCLIP; report and ignore |
| StreetCLIP | `~/models/streetclip/` (`pytorch_model.bin` 1.7 GB, `vocab.json`, `merges.txt`, `preprocessor_config.json`, the card's two photos) | HF `geolocal/StreetCLIP`, downloaded 2026-12-21; licence CC-BY-NC-4.0 confirmed on the card — optional, never required |
| Current geovision clients | `~/dev/MCP_geovision/src/geovision/models.py` `geoclip_predict`, `streetclip_rank` | PyTorch + transformers; gallery features cached per process |
| ViT-L/14 kernels to reuse | `~/dev/i.coregistration.opencl/roma.c` (DINOv2 ViT-L/14: same width 1024, 24 blocks, 16 heads, patch 14), `~/dev/i.sam3.opencl` (`gemm_big`), `~/dev/i.dofa.opencl` (ViT) | Section 9 |
| BPE tokenizer to reuse | `~/dev/sam3_opencl/src/tokenizer.c` (CLIP's `bpe_simple_vocab_16e6.txt.gz`, installed by `libsam3cl0` in `/usr/share/sam3cl/`) | context 32 there, 77 here |
| torch zip reader | `~/dev/i.coregistration.opencl/pth_loader.c` | for the GeoCLIP `.pth` heads |

## 2. Model specification

### 2.1 Image preprocessing (`preprocessor_config.json`)

Resize the shortest side to 224 (336 for StreetCLIP), bicubic
(`resample 3`, PIL with antialias: implement PIL's separable filter with
the support scaled by the downscale factor, or parity fails), centre crop
224 x 224, RGB / 255, normalise with mean (0.48145466, 0.4578275,
0.40821073) and std (0.26862954, 0.26130258, 0.27577711).

### 2.2 Vision tower (CLIP ViT-L/14)

Patch embedding conv 3 -> 1024, kernel 14, stride 14, **no bias**;
class token + 256 patches = 257 tokens (577 at 336); learned position
embedding; `pre_layrnorm`; 24 pre-norm blocks (LN eps 1e-5, 16 heads of
64, MLP 1024 -> 4096 -> 1024 with **quick_gelu** `x * sigmoid(1.702 x)`);
`post_layernorm` on the class token; `visual_projection` 1024 -> 768,
no bias. Differences from RoMa's DINOv2: no LayerScale, quick_gelu
instead of GELU, `pre_layrnorm`, no registers.

### 2.3 Text tower

BPE (49 408 tokens), start 49406, end 49407, pad = end token, context 77,
lower-case cleaning; token + position embeddings; 12 pre-norm causal
blocks (768 wide, 12 heads, MLP 3072, quick_gelu); `final_layer_norm`;
pooled at the end-token position (`argmax(input_ids)`, the legacy path
since `eos_token_id` is 2 in the config); `text_projection` 768 -> 768,
no bias. Logits = `exp(logit_scale)` x cosine.

### 2.4 GeoCLIP

- Image head: CLIP image embedding (768) -> Linear 768 -> 768, ReLU,
  Linear 768 -> 512.
- Location encoder: (lat, lon) in degrees -> Equal Earth projection
  (A1 1.340264, A2 -0.081106, A3 0.000893, A4 0.003796, scale 66.50336 /
  180); three capsules with sigma 1, 16, 256, each: random Fourier
  features with a stored `b` [256, 2], `cat(cos 2 pi B v, sin 2 pi B v)`
  (512) -> Linear 512 -> 1024, ReLU, 1024 -> 1024, ReLU, 1024 -> 1024,
  ReLU -> head 1024 -> 512; the three outputs **summed**.
- Prediction: both normalised, `exp(logit_scale)` x image . gallery^T,
  softmax over the gallery, top-k.
- Gallery cache: 100 000 x 512 normalised features (205 MB fp32, 102 MB
  fp16) in `$HOME/models/geoclip/gallery-<sha1 of weights and csv>.bin`,
  built once (about 2 TFLOP), reused by every call.

## 3. Budget on the target machine

Iris Xe (NEO), 15 GB: vision tower 304 M params (1.2 GB fp32, 0.6 GB
fp16), text tower 123 M (0.5 GB); about 160 GFLOP per image at 224 and
350 at 336, so well under a second per image at 900 GFLOP/s; gallery build
a few seconds once.

## 4. Conventions for this repository

As `~/dev/hypersigma_opencl/TODO.md` Section 4, with the prefix `clipcl`
/ `CLIPCL_`: C11, CMake, clang-format; Unlicense with SPDX headers and no
COPYRIGHT line, upstream notices (CLIP, GeoCLIP: MIT) in `NOTICE`;
embedded kernels; `--profile auto|cpu|igpu|dgpu|egpu`
(`CLIPCL_PROFILE`), logged, loud failure when forced; `--precision
fp32|fp16`; the bandwidth rules (iGPU mapping, fused epilogues, resident
weights); `cpu` kernels or host BLAS; `CLIPCL_PROFILE_KERNELS=1`;
MetaMonitor slots `clipcl-<command>-<pid>` citing
https://github.com/YannChemin/MetaMonitor; weights in
`$CLIPCL_MODELS` or `$HOME/models/{geoclip,streetclip}`; offline after
the first fetch (`--no-download`, `CLIPCL_OFFLINE=1`); no git commits.

## 5. Work plan

- **P0 Reference (PyTorch, tests only):** venv with torch CPU and
  transformers; golden dumps on `geoclip/images/Kauai.png` and three
  photos from `~/RSDATA`: preprocessed tensor, every vision block, image
  and text embeddings, GeoCLIP location features for 1 000 gallery
  points, top-5 GPS; StreetCLIP's goldens came with P7 (licence
  checked, weights on disk).
- **P1 Weights:** safetensors reader (CLIP, StreetCLIP), torch zip reader
  (GeoCLIP heads, from `pth_loader.c`), conversion to fp16 on load;
  first-run fetch with `.part`, resume, sha256, sizes printed.
- **P2 Kernels:** GEMM with epilogues (bias, quick_gelu, residual) from
  `gemm_big`; LayerNorm; attention for 257/577 tokens (flash-style,
  softmax fused) and causal 77; patch-embed GEMM; RFF cos/sin; top-k.
- **P3 Preprocessing:** PIL-exact bicubic resize, crop, normalise;
  GDAL or stb-style reading of JPEG/PNG/TIFF in the command only.
- **P4 Vision tower, P5 text tower, P6 GeoCLIP, P7 StreetCLIP**, each
  checked block by block against P0.
- **P8 Interfaces:** C API (`clipcl_abi_version`, context, `clipcl_model_load`
  kinds `CLIPCL_CLIP_L14`, `CLIPCL_STREETCLIP`, `CLIPCL_GEOCLIP`;
  `clipcl_image_embed`, `clipcl_text_embed`, `clipcl_rank`,
  `clipcl_geolocate(top_k, gallery)`, `clipcl_gallery_build`; error codes
  and message buffer, progress and log callbacks, no global state,
  `-fvisibility=hidden`); CLI; Python module (`Context`, `Model`,
  `geolocate(img, top_k) -> [(lat, lon, p)]`, `rank(img, labels)`,
  ABI check at import); pkg-config, CMake config, `clipcl.1`,
  `libclipcl.3`.
- **P9 Performance** (mains power, `upower` logged): NEO, rusticl, PoCL
  `cpu`; fp16 vs fp32.
- **P10 Packaging:** four packages, symbols file, autopkgtest, lintian
  `-I --pedantic` clean, schroot install test.
- **P11 Geovision (item 16):** `geoclip_predict` and `streetclip_rank`
  call `clipcl` through `python3-clipcl`; fake-module test; `transformers`
  and the `~/dev/geo-clip` path leave the run time (feeds item 19).

## 6. Validation tolerances

Each kernel max abs error <= 1e-5 x max; each block relative L2 <= 1e-4;
embeddings cosine >= 0.9999 (fp16 >= 0.999); GeoCLIP top-5 identical in
order on the P0 images, probabilities within 1e-3; rank order identical
for StreetCLIP labels.

Exception: the GeoCLIP location encoder's raw features are checked at
5e-4 relative L2. The reference computes the Equal Earth projection in
torch float32 (vectorised sin/cos/asin, ~1 ULP off glibc per op); this
port projects in double and rounds once. The ~3 ULP coordinate
difference is amplified by the sigma=256 capsule (|b| up to 1022) into
~1.8e-4 of feature difference; a float32 host projection measures no
better, so the gap is the reference's own EE precision, not the kernel
chain (rff and GEMM are checked to 1e-5 in test_kernels). Normalised
cosine (1.000000) and the top-5 geolocation remain the acceptance
criteria.

## 7. Open questions & risks

1. ~~StreetCLIP licence~~ **resolved** (2026-12-21): the card confirms
   CC-BY-NC-4.0 (non-commercial); the weights are on disk and stay
   optional — nothing in the library requires them and test_streetclip
   skips (77) without.
2. PIL bicubic parity: small resize differences shift the embedding;
   test against PIL, not against a textbook bicubic.
3. Non-ASCII labels: sam3cl's tokenizer refuses them; implement the
   Unicode cleaning (ftfy-like NFC + whitespace) or fail loudly.
4. Gallery cache invalidation: key it on the weights and CSV hashes.

## 8. Effort, *estimate*

P0-P1 1 day; P2-P3 1.5; P4-P7 1.5-2; P8 1.5; P9-P10 1-1.5; P11 0.25.
**Total 6.5-8 working days.**

## 9. Other tools used, their OpenCL versions & PyTorch/CUDA dependencies

Checked 18 December 2026 against the local trees and `github.com/YannChemin`.

| Component used | Upstream needs | OpenCL version on this PC | Public on GitHub |
|---|---|---|---|
| CLIP ViT-L/14 via `transformers` (GeoCLIP, StreetCLIP) | PyTorch, `transformers`; CUDA optional | none yet (this project); closest ViT-L/14: `i.coregistration.opencl` `roma.c` (DINOv2) | yes |
| openai CLIP reference code | PyTorch; CUDA by default | none | - |
| GeoCLIP heads and location encoder | PyTorch | none yet (this project) | - |
| BPE tokenizer | Python (`ftfy`, `regex`) | `sam3_opencl` (`tokenizer.c`, C) | yes |
| GEMM, progress | - | `i.sam3.opencl` | yes |
| ViT blocks (other) | - | `i.dofa.opencl` | yes |
| kernel embedding, JSON, Debian shape | - | `yolo_opencl`, `sam3_opencl` | yes |
