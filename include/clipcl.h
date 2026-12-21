/*
 * SPDX-License-Identifier: Unlicense
 *
 * Public C API for libclipcl.
 */
#ifndef CLIPCL_H
#define CLIPCL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(CLIPCL_BUILDING) && defined(__GNUC__)
#pragma GCC visibility push(default)
#endif

#define CLIPCL_VERSION_MAJOR 0
#define CLIPCL_VERSION_MINOR 1
#define CLIPCL_VERSION_PATCH 0
#define CLIPCL_VERSION "0.1.0"
#define CLIPCL_ABI_VERSION 0

const char *clipcl_version(void);
int clipcl_abi_version(void);

typedef enum {
    CLIPCL_PROFILE_AUTO = 0,
    CLIPCL_PROFILE_CPU,
    CLIPCL_PROFILE_IGPU,
    CLIPCL_PROFILE_DGPU,
    CLIPCL_PROFILE_EGPU
} clipcl_profile;

typedef enum {
    CLIPCL_PRECISION_FP32 = 0,
    CLIPCL_PRECISION_FP16
} clipcl_precision;

typedef enum {
    CLIPCL_OK = 0,
    CLIPCL_ERR_ARG = -1,
    CLIPCL_ERR_IO = -2,
    CLIPCL_ERR_FORMAT = -3,
    CLIPCL_ERR_OOM = -4,
    CLIPCL_ERR_BACKEND = -5,
    CLIPCL_ERR_UNSUPPORTED = -6
} clipcl_status;

typedef enum {
    CLIPCL_MODEL_CLIP_L14 = 0,
    CLIPCL_MODEL_STREETCLIP = 1,
    CLIPCL_MODEL_GEOCLIP = 2
} clipcl_model_kind;

typedef struct clipcl_ctx clipcl_ctx;
typedef struct clipcl_model clipcl_model;

typedef struct {
    int abi_version;
    clipcl_profile profile;
    clipcl_precision precision;
    int verbose;
} clipcl_ctx_opts;

typedef struct {
    float lat;
    float lon;
    float prob;
} clipcl_geo_pred;

typedef void (*clipcl_log_fn)(int level, const char *msg, void *user);

clipcl_ctx *clipcl_ctx_create(const clipcl_ctx_opts *opts, char *err, size_t errsz);
void clipcl_ctx_destroy(clipcl_ctx *ctx);

clipcl_model *clipcl_model_load(clipcl_ctx *ctx, clipcl_model_kind kind,
                                const char *path, char *err, size_t errsz);
void clipcl_model_destroy(clipcl_model *model);

int clipcl_image_embed(clipcl_model *model, const unsigned char *rgb, int width,
                       int height, int stride, float *out768, char *err, size_t errsz);
int clipcl_text_embed(clipcl_model *model, const char *const *texts, int n,
                      float *out768n, char *err, size_t errsz);
int clipcl_rank(clipcl_model *model, const unsigned char *rgb, int width,
                int height, int stride, const char *const *labels, int n,
                float *out_probs, char *err, size_t errsz);
int clipcl_geolocate(clipcl_model *model, const unsigned char *rgb, int width,
                     int height, int stride, int top_k, clipcl_geo_pred *out,
                     char *err, size_t errsz);

#if defined(CLIPCL_BUILDING) && defined(__GNUC__)
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
}
#endif

#endif
