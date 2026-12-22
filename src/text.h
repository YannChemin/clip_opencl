/* SPDX-License-Identifier: Unlicense
 * text.h — the CLIP text tower (P5).
 */
#ifndef CLIPCL_TEXT_H
#define CLIPCL_TEXT_H

#include "ops.h"

/* Fixed by the architecture (TODO section 2.3): 768 wide, 12 heads of
 * 64, MLP 3072, 12 pre-norm causal blocks, context 77, vocabulary
 * 49408, projection 768 -> 768. */
#define CLIPCL_TEXT_WIDTH 768
#define CLIPCL_TEXT_HEADS 12
#define CLIPCL_TEXT_HEAD_DIM 64
#define CLIPCL_TEXT_MLP 3072
#define CLIPCL_TEXT_BLOCKS 12
#define CLIPCL_TEXT_CONTEXT 77
#define CLIPCL_TEXT_VOCAB 49408
#define CLIPCL_TEXT_EPS 1e-5f
/* head_dim^-0.5 with head_dim = 64, exactly representable. */
#define CLIPCL_TEXT_ATTN_SCALE 0.125f

/* A loaded text tower. The struct is opaque; weights and scratch
 * buffers live on the device of the ops given at load. */
struct clipcl_text;

/* Load every text_model tensor of the CLIP weight file at
 * weights_path (safetensors or torch zip; StreetCLIP's
 * pytorch_model.bin holds the same names). Linear weights are uploaded
 * through ocl_upload_weight (half
 * when the backend runs precision=fp16); everything the non-GEMM
 * kernels read (the token and position embeddings, layer-norm gains,
 * the biases) stays float.
 *
 * Returns the tower, or NULL with err set when the file cannot be
 * opened or a tensor is missing or has the wrong element count. */
struct clipcl_text *clipcl_text_load(struct ops *o, const char *weights_path,
                                     char *err, size_t errsz);

void clipcl_text_free(struct clipcl_text *t);

/* The backend the tower runs on; input buffers (clipcl_text_run's
 * ids) belong to it and are uploaded and released through it. */
struct ocl_backend *clipcl_text_ocl(const struct clipcl_text *t);

/* Run the tower on ids, ntok (1 to CLIPCL_TEXT_CONTEXT) token ids as
 * produced by clipcl_bpe_tokenize. embed, when not NULL, receives the
 * 768-float projected embedding pooled at the end-token position (the
 * first occurrence of the largest id, as torch.argmax). Each cap_idx[c]
 * (0 to CLIPCL_TEXT_BLOCKS - 1) reads the output of that block (after
 * both residuals) into cap_out[c], ntok * CLIPCL_TEXT_WIDTH floats on
 * the host. Returns 0, or -1 with err set on bad arguments. */
int clipcl_text_run(struct clipcl_text *t, const int *ids, int ntok,
                    float *embed, const int *cap_idx, float **cap_out, int ncap,
                    char *err, size_t errsz);

#endif /* CLIPCL_TEXT_H */