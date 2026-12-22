/* SPDX-License-Identifier: Unlicense
 * vision.h — the CLIP ViT-L/14 vision tower (P4).
 */
#ifndef CLIPCL_VISION_H
#define CLIPCL_VISION_H

#include "ops.h"

/* Fixed by the architecture (TODO section 2.2): 1024 wide, 16 heads of
 * 64, MLP 4096, 24 pre-norm blocks, patch 14, projection to 768. */
#define CLIPCL_VISION_WIDTH 1024
#define CLIPCL_VISION_HEADS 16
#define CLIPCL_VISION_HEAD_DIM 64
#define CLIPCL_VISION_MLP 4096
#define CLIPCL_VISION_BLOCKS 24
#define CLIPCL_VISION_PROJ 768
#define CLIPCL_VISION_PATCH 14
#define CLIPCL_VISION_EPS 1e-5f
/* head_dim^-0.5 with head_dim = 64, exactly representable. */
#define CLIPCL_VISION_ATTN_SCALE 0.125f

/* A loaded vision tower. The struct is opaque; weights and scratch
 * buffers live on the device of the ops given at load. */
struct clipcl_vision;

/* Load every vision_model tensor of the CLIP weight file at
 * weights_path (safetensors or torch zip; StreetCLIP's
 * pytorch_model.bin holds the same names) and allocate the scratch
 * buffers for an input of size x size
 * (224 or 336; a multiple of CLIPCL_VISION_PATCH). Linear weights are
 * uploaded through ocl_upload_weight (half when the backend runs
 * precision=fp16); everything the non-GEMM kernels read (layer-norm
 * gains, class/position embeddings, the patch-conv operand A) stays
 * float.
 *
 * Returns the tower, or NULL with err set when the file cannot be
 * opened or a tensor is missing or has the wrong element count. */
struct clipcl_vision *clipcl_vision_load(struct ops *o,
                                         const char *weights_path, int size,
                                         char *err, size_t errsz);

void clipcl_vision_free(struct clipcl_vision *v);

/* Input size the tower was loaded for (224 or 336). */
int clipcl_vision_size(const struct clipcl_vision *v);

/* The backend the tower runs on; input buffers (clipcl_vision_run's
 * img) belong to it and are uploaded and released through it. */
struct ocl_backend *clipcl_vision_ocl(const struct clipcl_vision *v);

/* Run the tower on img, a (3, size, size) channel-major float buffer
 * on the device (the preprocessed image, CHW as produced by
 * clipcl_preprocess). embed, when not NULL, receives the 768-float
 * projected class-token embedding on the host. Each cap_idx[c] (0 to
 * CLIPCL_VISION_BLOCKS - 1) reads the output of that block (after both
 * residuals, as the P0 golden dumps capture them) into cap_out[c],
 * (size + 1) * CLIPCL_VISION_WIDTH floats on the host. Returns 0, or
 * -1 with err set on bad arguments. */
int clipcl_vision_run(struct clipcl_vision *v, cl_mem img, float *embed,
                      const int *cap_idx, float **cap_out, int ncap, char *err,
                      size_t errsz);

#endif /* CLIPCL_VISION_H */