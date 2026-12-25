/* SPDX-License-Identifier: Unlicense
 * geoclip.h — the GeoCLIP heads (P6).
 *
 * GeoCLIP puts a small image MLP and a location encoder on top of the
 * CLIP ViT-L/14 embedding (tests/ref/make_reference.py, the geo-clip
 * sources):
 *
 *   image head:  CLIP image embedding (768) -> Linear 768->768, ReLU,
 *                Linear 768->512                image_encoder_mlp_weights
 *   location encoder: (lat, lon) degrees -> Equal Earth projection ->
 *                three capsules (sigma 1, 16, 256), each random Fourier
 *                features with a stored b [256, 2] -> cat(cos, sin)
 *                (512) -> Linear 512->1024 ReLU -> 1024->1024 ReLU ->
 *                1024->1024 ReLU -> head 1024->512; the three outputs
 *                summed                         location_encoder_weights
 *   geolocate:   both L2-normalised, exp(logit_scale) x image . gallery^T,
 *                softmax over the gallery, top-k    logit_scale_weights
 */
#ifndef CLIPCL_GEOCLIP_H
#define CLIPCL_GEOCLIP_H

#include "ops.h"

/* Fixed by the architecture (TODO section 2.4). */
#define CLIPCL_GEO_CAPS 3  /* the three capsules */
#define CLIPCL_GEO_RFF 256 /* frequencies per capsule */
#define CLIPCL_GEO_DIM 512 /* feature width of the heads */
#define CLIPCL_GEO_MLP 768 /* the image head's hidden width */
/* F.normalize's default floor. */
#define CLIPCL_GEO_EPS 1e-12f

/* A loaded GeoCLIP. The struct is opaque; weights and scratch live on
 * the device of the ops given at load. */
struct clipcl_geoclip;

/* Load the three torch-zip checkpoints: the image MLP, the location
 * encoder (three capsules) and the (bare scalar) logit scale. Linear
 * weights that only ever feed a GEMM as operand B go through
 * ocl_upload_weight (half with precision=fp16); the biases and the
 * RFF frequency matrices (read by the rff kernel, not a GEMM) stay
 * float.
 *
 * Returns the model, or NULL with err set when a file is missing, a
 * tensor is absent or has the wrong element count. */
struct clipcl_geoclip *clipcl_geoclip_load(struct ops *o, const char *mlp_path,
                                           const char *locenc_path,
                                           const char *logit_path, char *err,
                                           size_t errsz);

void clipcl_geoclip_free(struct clipcl_geoclip *g);
/* Drop the buffers grown on demand, after a failed call. */
void clipcl_geoclip_reset(struct clipcl_geoclip *g);

/* The backend the model runs on; buffers belong to it. */
struct ocl_backend *clipcl_geoclip_ocl(const struct clipcl_geoclip *g);

/* The image head: the CLIP image embedding emb (768 floats) through
 * Linear 768->768 + ReLU + Linear 768->512 into out (512 floats, raw,
 * not normalised). Returns 0, or -1 with err on bad arguments. */
int clipcl_geoclip_image_head(struct clipcl_geoclip *g, const float *emb,
                              float *out, char *err, size_t errsz);

/* The location encoder: n points coords (n, 2) as (lat, lon) degrees
 * through the Equal Earth projection and the three capsules (summed)
 * into out (n, 512) raw features. Returns 0, or -1 with err on bad
 * arguments. */
int clipcl_geoclip_locenc(struct clipcl_geoclip *g, const float *coords, int n,
                          float *out, char *err, size_t errsz);

/* The gallery: encode the n points coords (lat, lon degrees) and
 * L2-normalise, returning a device buffer of (n, 512) normalised
 * features the caller releases with ocl_release. When cache_path is not
 * NULL and the file holds exactly n * 512 floats, it is read instead of
 * recomputed; otherwise the features are computed and written to it.
 * Returns the buffer, or NULL with err. */
cl_mem clipcl_geoclip_gallery(struct clipcl_geoclip *g, const float *coords,
                              int n, const char *cache_path, char *err,
                              size_t errsz);

/* The cache key: the first 32 hex characters of the SHA-256 over the
 * location-encoder weights and the gallery CSV, so a cache file is
 * invalidated when either changes (TODO section 7, item 4). out_hex
 * holds 32 chars + NUL. Returns 0, or -1 with err on an IO problem. */
int clipcl_geoclip_cache_key(const char *locenc_path, const char *csv_path,
                             char out_hex[33], char *err, size_t errsz);

/* Geolocate: score one image feature img_feat (512 floats, raw — it is
 * L2-normalised here) against a gallery of ng normalised 512-dim device
 * features; exp(logit_scale) x image . gallery^T, softmax over the
 * gallery, top-k. idxs (k ints) and probs (k floats, the softmax
 * probabilities) receive the result, descending. k must be 1..32.
 * Returns 0, or -1 with err on bad arguments. */
int clipcl_geoclip_predict(struct clipcl_geoclip *g, const float *img_feat,
                           cl_mem gallery, int ng, int k, int *idxs,
                           float *probs, char *err, size_t errsz);

#endif /* CLIPCL_GEOCLIP_H */