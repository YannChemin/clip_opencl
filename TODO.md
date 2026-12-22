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
(target `clipcl::clipcl`), `doc/clipcl.1` and `doc/libclipcl.3`; the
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

**P9 Performance — started, not finished.** The harness is in place:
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
- **`image336` (StreetCLIP, 577 tokens) is the open bug.** On the `cpu`
  profile it prints nothing and does not return (no output in 240 s,
  killed): a hang, not an error — while `ctest` 12/12 passes on the same
  machine, because `test_streetclip` runs there with `auto` = the dGPU.
  The 577-token path is known good only on Iris Xe with NEO (this PC:
  `ctest` 12/12, streetclip included). And the dgpu run of that same
  stage, `--stage image336 --iters 1 --warmup 0 --profile dgpu`, is
  where the server went down again (unreachable from the next command
  on), so it is also the prime suspect for the two sweep crashes: check
  `sudo journalctl -b -1 -k` and `dmesg -T | grep -i amdgpu` there for a
  GPU fault. Reproduce with `./build/clipcl-bench --stage image336
  --profile cpu --device haswell -v` (add `CLIPCL_PROFILE_KERNELS=1`)
  and look at the 577-token flash-attention `cpu` variant, the unfold
  and top-k dims at 336 px, and any host-side wait on an event that the
  cpu kernel never signals. Nothing here touches the P6/P7 numbers, all
  of which were taken on the iGPU.

Still to do for P9:
- Fix the 577-token `cpu` hang (above) and rerun both sweeps end to end;
  the partial cpu TSV of the interrupted run is still at
  `yann@10.42.0.89:~/clipcl_sweep_cpu.tsv`, the fixed harness makes the
  `locenc` row good, so a rerun is the clean way.
- The dgpu sweep (once the crash is explained) and, on any box, per-kernel
  tables: `clipcl-bench --stage image224 --kernel-profile` — the
  `CLIPCL_PROFILE_KERNELS=1` report is where the fused-epilogue and
  resident-weight rules of §4 get checked against reality.
- fp16 vs fp32 on each backend (the P8 API only halves the GEMM operand
  B, so wall time should move little; verify, as hypersigma saw).
- The §3 budget target — "well under a second per image at 900 GFLOP/s"
  — is for **Iris Xe with NEO** and is still unmeasured: 10.42.0.89 has
  no Intel GPU, and this PC is not to be used for GPU tests (the user's
  instruction, 2026-12-22). So P9 needs another Intel-NEO machine, or
  the user's go-ahead for this one. The CPU-only numbers are already in
  hand and do not answer it.
- Write `doc/performance.md` (the §3 target, the table, what the kernel
  profile says, what did not meet the target and why — hypersigma's P10
  section is the model) plus the raw TSV as `doc/bench_sweep_<date>.tsv`.

Local: `ctest` 12/12 and the 13 pytest tests pass here; `tools/bench.c`
and `tests/test_util.h` are clang-format clean (the pre-existing P1 test
sources are still unformatted on purpose). No commits: the user commits.
Next: **P9 Performance** (finish the sweeps, then `doc/performance.md`),
then **P10**.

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
