/*
 * MODULE:     libclipcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Public C API of libclipcl: run CLIP ViT-L/14, GeoCLIP and
 *             StreetCLIP on any OpenCL device — image and text embeddings,
 *             zero-shot label ranking and GPS geolocation of a photo —
 *             without PyTorch, transformers, CUDA or Python at run time.
 *
 * SPDX-License-Identifier: Unlicense
 *
 * Typical use:
 *
 *     clipcl_ctx *ctx = clipcl_ctx_create(NULL, err, sizeof(err));
 *     clipcl_model *m = clipcl_model_load(ctx, CLIPCL_GEOCLIP, NULL, err,
 *                                         sizeof(err));
 *     unsigned char rgb[w * h * 3];        // decoded by the caller
 *     clipcl_geo_pred top[5];
 *     clipcl_geolocate(m, rgb, w, h, 3, w * 3, 5, top, err, sizeof(err));
 *     clipcl_model_free(m);
 *     clipcl_ctx_destroy(ctx);
 *
 * Every function that can fail takes an error buffer and returns NULL or
 * a negative clipcl_status on failure. Nothing is printed unless verbose
 * output was requested. The library is decoder-free (callers decode
 * images with GDAL, stb, ...) and never touches the network inside
 * clipcl_model_load(): weights are fetched up front with
 * clipcl_models_fetch() or `clipcl fetch`. No global state (but the
 * per-kernel timing table): everything hangs off the context and the
 * model.
 *
 * Threads (since 0.1.1; 0.1.0 silently returned wrong results): a
 * context and its models may be used from several threads at once. Each
 * context holds a lock, so calls on one context, whatever the model, run
 * one after the other; contexts are independent and may run in parallel.
 * Progress and log callbacks run with the lock held: they may call the
 * library from the same thread, but must not wait for another thread
 * that uses the context. No call may be running or waiting on a model
 * when it is freed. A context may be destroyed before its models: the
 * device is released with the last of them.
 */
#ifndef CLIPCL_H
#define CLIPCL_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The library is built with hidden visibility; this exports the API. */
#if defined(CLIPCL_BUILDING) && defined(__GNUC__)
#pragma GCC visibility push(default)
#endif

#define CLIPCL_VERSION_MAJOR 0
#define CLIPCL_VERSION_MINOR 1
#define CLIPCL_VERSION_PATCH 1
#define CLIPCL_VERSION "0.1.1"
/* Binary interface version: equal to the library SOVERSION, bumped with
 * it on any incompatible change. Bindings (the Python module) compare it
 * with clipcl_abi_version() at load time. */
#define CLIPCL_ABI_VERSION 0

const char *clipcl_version(void);
int clipcl_abi_version(void);

/* Failures (since 0.1.1; 0.1.0 aborted the process): when the device or the
 * memory fails during a call, the call returns CLIPCL_ERR_BACKEND or
 * CLIPCL_ERR_OOM (NULL for a create or load), the content of its output is
 * undefined, and err names the failure and says to relaunch the analysis.
 * There is no silent retry. The context and its models stay usable: the
 * same call can be made again. If it keeps failing the device is probably
 * lost, and needs a new context: restart the program. */

/* ------------------------------------------------------------------------
 * Device context. */

typedef enum {
    CLIPCL_PROFILE_AUTO = 0, /* From the device properties. */
    CLIPCL_PROFILE_CPU,      /* CPU device (PoCL): CPU kernels. */
    CLIPCL_PROFILE_IGPU,     /* GPU sharing host memory: mapped transfers. */
    CLIPCL_PROFILE_DGPU,     /* GPU with its own memory on internal PCIe. */
    CLIPCL_PROFILE_EGPU      /* GPU behind a slow link (Thunderbolt,
                                PoCL-Remote): pinned staging buffer. */
} clipcl_profile;

typedef enum {
    CLIPCL_PRECISION_FP32 = 0, /* Weights in single precision. */
    CLIPCL_PRECISION_FP16      /* GEMM weight matrices stored as half,
                                  arithmetic in single precision. */
} clipcl_precision;

typedef enum {
    CLIPCL_OK = 0,
    CLIPCL_ERR_ARG = -1,        /* Bad argument. */
    CLIPCL_ERR_IO = -2,         /* File missing, unreadable or wrong size. */
    CLIPCL_ERR_FORMAT = -3,     /* Weights or input not in the expected
                                   format. */
    CLIPCL_ERR_OOM = -4,        /* Out of memory, host or device. */
    CLIPCL_ERR_BACKEND = -5,    /* No OpenCL device, or kernel failure. */
    CLIPCL_ERR_UNSUPPORTED = -6 /* Operation not available for this model
                                   kind (e.g. text on GeoCLIP). */
} clipcl_status;

typedef enum {
    CLIPCL_CLIP_L14 = 0,   /* openai/clip-vit-large-patch14: 224 px image
                              and 77-token text embeddings, zero-shot
                              label ranking. */
    CLIPCL_STREETCLIP = 1, /* geolocal/StreetCLIP (CC-BY-NC-4.0, optional):
                              the same at 336 px, fine-tuned for
                              geolocalisation. */
    CLIPCL_GEOCLIP = 2     /* GeoCLIP: the CLIP image embedding through
                              the GeoCLIP heads, geolocation against the
                              100 000-point GPS gallery (or a custom
                              CSV). No text side. */
} clipcl_model_kind;

/* Progress of a long call (model load, gallery build, download): fraction
 * of the whole call done (0 to 1, never decreasing) and the current
 * stage. */
typedef void (*clipcl_progress_fn)(void *user, double fraction,
                                   const char *stage);

/* Messages: level 0 warning, 1 message, 2 detail, 3 debugging. When set,
 * it replaces printing on stderr. */
typedef void (*clipcl_log_fn)(void *user, int level, const char *msg);

typedef struct {
    /* Device selection: a case-insensitive substring of the platform or
     * device name ("pocl", "Iris", "rusticl"), or "P:D" platform and
     * device indices; NULL or "" picks the first GPU that builds the
     * kernels, else the first device that does. Also read from
     * $CLIPCL_DEVICE when NULL. */
    const char *device;
    /* Device profile; the default reads $CLIPCL_PROFILE
     * ("auto", "cpu", "igpu", "dgpu", "egpu"). A profile that cannot run
     * fails loudly; there is no silent fallback. */
    clipcl_profile profile;
    clipcl_precision precision;
    /* 0 silent, 1 messages and warnings on stderr, 2 details, 3 debugging
     * output and per-kernel timing. */
    int verbose;
    clipcl_progress_fn progress;
    clipcl_log_fn log;
    void *user; /* Passed to progress and log. */
} clipcl_ctx_options;

typedef struct clipcl_ctx clipcl_ctx;
typedef struct clipcl_model clipcl_model;

void clipcl_ctx_options_default(clipcl_ctx_options *o);
clipcl_ctx *clipcl_ctx_create(const clipcl_ctx_options *o, char *err,
                              size_t errsz);
void clipcl_ctx_destroy(clipcl_ctx *ctx);
const char *clipcl_ctx_device_name(const clipcl_ctx *ctx);
const char *clipcl_ctx_platform_name(const clipcl_ctx *ctx);
clipcl_profile clipcl_ctx_profile(const clipcl_ctx *ctx);
/* Why the profile was chosen ("GPU sharing host memory", "forced"). */
const char *clipcl_ctx_profile_reason(const clipcl_ctx *ctx);
const char *clipcl_profile_name(clipcl_profile p);
/* Parse "auto", "cpu", "igpu", "dgpu", "egpu"; -1 if unknown. */
int clipcl_profile_parse(const char *s);
/* Parse "fp32", "fp16"; -1 if unknown. */
int clipcl_precision_parse(const char *s);
/* The model-kind names "clip", "streetclip", "geoclip"; NULL if unknown. */
const char *clipcl_model_kind_name(clipcl_model_kind kind);
/* Print the OpenCL platforms and devices, with their detected profile. */
int clipcl_list_devices(FILE *out);
/* Per-kernel timing (verbose >= 3 or $CLIPCL_PROFILE_KERNELS=1): calls,
 * event and wall time, achieved GFLOP/s and GB/s, since the context was
 * created. */
void clipcl_print_profile(const clipcl_ctx *ctx);

/* ------------------------------------------------------------------------
 * Weights. The registry pins 24 artifacts (sizes and SHA-256) under the
 * models root: $CLIPCL_MODELS or $HOME/models. StreetCLIP is
 * CC-BY-NC-4.0: optional, never required, never redistributed. */

/* The central weights folder into buf (never fails). */
int clipcl_default_models_dir(char *buf, size_t len);

/* The folder holding one model kind's files, into buf: for CLIPCL_CLIP_L14
 * <root>/geoclip/clip-vit-large-patch14, for CLIPCL_STREETCLIP
 * <root>/streetclip, for CLIPCL_GEOCLIP <root>/geoclip (root NULL: the
 * default models folder). Returns 0, or negative on a bad kind or a too
 * small buf. */
int clipcl_model_dir(clipcl_model_kind kind, const char *root, char *buf,
                     size_t len);

/* Which of the files clipcl_model_load() needs for kind are present under
 * root (NULL: the default models folder), with the pinned size: counted
 * in n_present and n_missing (either may be NULL). Returns 0, or negative
 * on a bad kind. */
int clipcl_models_present(clipcl_model_kind kind, const char *root,
                          int *n_present, int *n_missing);

/* Fetch the missing files of kind from the pinned URLs, SHA-256 verified
 * and resumable (.part files). o->confirm asks before downloading (the
 * CLI asks before the 1.7 GB files); o->progress reports each file. With
 * o->offline set, nothing is fetched and the missing files are reported
 * instead. Returns 0 when every file is present afterwards, or negative
 * (CLIPCL_ERR_IO on a failed or skipped download). */
typedef struct {
    int offline; /* never touch the network */
    int yes;     /* do not ask: download everything missing */
    /* Return 1 to download, 0 to skip (the file stays missing). */
    int (*confirm)(void *user, const char *path, long long total_bytes);
    /* frac in [0, 1]; called at a few Hz and once at 1.0. */
    void (*progress)(void *user, double frac, const char *path);
    void *user;
} clipcl_fetch_options;

int clipcl_models_fetch(clipcl_ctx *ctx, clipcl_model_kind kind,
                        const char *root, const clipcl_fetch_options *o,
                        char *err, size_t errsz);

/* ------------------------------------------------------------------------
 * Models. */

/* Load a model of the given kind. dir is the model folder (clipcl_model_dir
 * documents the layout of each); NULL resolves it from the default models
 * folder. Missing or wrong-size files fail with CLIPCL_ERR_IO naming the
 * file (fetch them first). The model keeps no global state; several
 * models may share one context. */
clipcl_model *clipcl_model_load(clipcl_ctx *ctx, clipcl_model_kind kind,
                                const char *dir, char *err, size_t errsz);
void clipcl_model_free(clipcl_model *model);

/* ------------------------------------------------------------------------
 * Inference. Images are plain photographs decoded by the caller: HWC
 * 8-bit, channels 3 (RGB) or 4 (RGBA, the alpha dropped like PIL's
 * convert("RGB")), stride the bytes between rows (>= channels * width;
 * padded rows are copied, not interpreted). */

/* The 768-float CLIP image embedding of one photo (the GeoCLIP image
 * feature comes from clipcl_geolocate, not from here). out holds
 * 768 floats. */
int clipcl_image_embed(clipcl_model *model, const unsigned char *rgb, int width,
                       int height, int channels, int stride, float *out,
                       char *err, size_t errsz);

/* The 768-float CLIP text embeddings of n texts (CLIP BPE: lower-case
 * cleaning, at most 75 tokens each); out holds n * 768 floats. Not
 * available on CLIPCL_GEOCLIP (CLIPCL_ERR_UNSUPPORTED). */
int clipcl_text_embed(clipcl_model *model, const char *const *texts, int n,
                      float *out, char *err, size_t errsz);

/* Zero-shot ranking of n labels (1 to 64) for one photo: out_order
 * holds the label indices sorted by probability (descending, equal
 * probabilities in ascending index order) and out_probs[j] the
 * probability of out_order[j] (all summing to 1). Not available on
 * CLIPCL_GEOCLIP. */
int clipcl_rank(clipcl_model *model, const unsigned char *rgb, int width,
                int height, int channels, int stride, const char *const *labels,
                int n, int *out_order, float *out_probs, char *err,
                size_t errsz);

/* One GPS guess: the geolocation of a gallery point, prob the softmax
 * probability over the whole gallery. */
typedef struct {
    float lat;
    float lon;
    float prob;
} clipcl_geo_pred;

/* Build the GPS gallery clipcl_geolocate scores against: csv NULL the
 * model's default coordinates_100K.csv, otherwise a "LAT,LON" CSV (header
 * line, e.g. places from ~/GISDATA). Every point is encoded and
 * L2-normalised on the device (about 2 TFLOP for 100 000, a few seconds)
 * and cached on disk next to the model, keyed by the hashes of the
 * location-encoder weights and of the CSV; a later call with the same
 * inputs reads the cache. Call once before clipcl_geolocate to score
 * against a custom gallery; geolocate builds the default gallery on its
 * first call otherwise. */
int clipcl_gallery_build(clipcl_model *model, const char *csv, char *err,
                         size_t errsz);

/* Geolocate one photo: the CLIP image embedding through the GeoCLIP
 * heads, scored against the gallery (clipcl_gallery_build, or the default
 * 100 000-point one built on first call). out holds top_k (1 to 100 000)
 * clipcl_geo_pred sorted by probability, descending. CLIPCL_GEOCLIP
 * only. */
int clipcl_geolocate(clipcl_model *model, const unsigned char *rgb, int width,
                     int height, int channels, int stride, int top_k,
                     clipcl_geo_pred *out, char *err, size_t errsz);

#if defined(CLIPCL_BUILDING) && defined(__GNUC__)
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
}
#endif

#endif /* CLIPCL_H */