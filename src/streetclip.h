/* SPDX-License-Identifier: Unlicense
 * streetclip.h — StreetCLIP (P7).
 *
 * StreetCLIP (HF geolocal/StreetCLIP, CC-BY-NC-4.0 — optional, never
 * required) is CLIP ViT-L/14-336 fine-tuned for geolocalisation. It
 * holds the same 592 HF CLIPModel tensors as openai/clip-vit-large-
 * patch14 under the same names — vision tower (336 px -> 577 tokens),
 * text tower, logit_scale — in one torch-zip file (pytorch_model.bin;
 * the weight source also accepts safetensors). This module composes
 * the P4 vision tower (size 336), the P5 text tower and the P5 BPE
 * tokenizer around that file, plus the zero-shot ranking: both
 * embeddings L2-normalised, exp(logit_scale) x image . text^T,
 * softmax over the labels, sorted (TODO section 0 D, section 2).
 */
#ifndef CLIPCL_STREETCLIP_H
#define CLIPCL_STREETCLIP_H

#include "ops.h"
#include "text.h" /* CLIPCL_TEXT_CONTEXT for the tokenizer buffer */

/* The image side (preprocessor_config.json): 336 px, 577 tokens. */
#define CLIPCL_STREETCLIP_SIZE 336
/* Most labels clipcl_streetclip_rank accepts. */
#define CLIPCL_STREETCLIP_MAX_LABELS 64
/* F.normalize's default floor, as in GeoCLIP. */
#define CLIPCL_STREETCLIP_EPS 1e-12f

/* A loaded StreetCLIP. The struct is opaque; weights and scratch live
 * on the device of the ops given at load. It is the CLIP zero-shot
 * rank composition: clipcl_streetclip_load is it at 336 px (StreetCLIP),
 * clipcl_rank_model_load at any other size (openai CLIP: 224). */
struct clipcl_streetclip;

/* Load the towers, the logit scale and the tokenizer: weights_path is
 * StreetCLIP's pytorch_model.bin (torch zip or safetensors), vocab_path
 * and merges_path the CLIP BPE files next to it. Returns the model, or
 * NULL with err set when a file is missing or a tensor is absent or
 * has the wrong element count. */
struct clipcl_streetclip *clipcl_streetclip_load(struct ops *o,
                                                 const char *weights_path,
                                                 const char *vocab_path,
                                                 const char *merges_path,
                                                 char *err, size_t errsz);

/* The same composition with the vision tower at any size that is a
 * multiple of CLIPCL_VISION_PATCH (openai CLIP ViT-L/14: 224, with its
 * model.safetensors — the same 592 HF CLIPModel tensors, logit_scale
 * included). clipcl_streetclip_load is this at
 * CLIPCL_STREETCLIP_SIZE. */
struct clipcl_streetclip *
clipcl_rank_model_load(struct ops *o, const char *weights_path,
                       const char *vocab_path, const char *merges_path,
                       int size, char *err, size_t errsz);

void clipcl_streetclip_free(struct clipcl_streetclip *s);
/* Drop the buffers grown on demand, after a failed call. */
void clipcl_streetclip_reset(struct clipcl_streetclip *s);

/* The backend the model runs on; input buffers belong to it. */
struct ocl_backend *clipcl_streetclip_ocl(const struct clipcl_streetclip *s);

/* The trained logit scale (logits are exp of it times the cosine). */
float clipcl_streetclip_logit_scale(const struct clipcl_streetclip *s);

/* Tokenize text (CLIP BPE: lower-case cleaning, SOT, at most
 * CONTEXT - 2 tokens, EOT, padding): ids must hold
 * CLIPCL_TEXT_CONTEXT ints. Returns CONTEXT, or -1 with err. */
int clipcl_streetclip_tokenize(struct clipcl_streetclip *s, const char *text,
                               int *ids, char *err, size_t errsz);

/* Image embedding: img is the preprocessed (3, 336, 336) channel-major
 * float buffer on the device (clipcl_preprocess output, uploaded);
 * embed (768 floats) receives the projected class-token embedding.
 * Each cap_idx[c] (0 to CLIPCL_VISION_BLOCKS - 1) reads that vision
 * block's output ((size + 1) * 1024 floats) into cap_out[c]; ncap 0
 * skips the captures. Returns 0, or -1 with err. */
int clipcl_streetclip_image(struct clipcl_streetclip *s, cl_mem img,
                            float *embed, const int *cap_idx, float **cap_out,
                            int ncap, char *err, size_t errsz);

/* Text embedding: the ntok ids (clipcl_streetclip_tokenize's output)
 * through the text tower; embed (768 floats) receives the projected
 * end-token embedding. Returns 0, or -1 with err. */
int clipcl_streetclip_text(struct clipcl_streetclip *s, const int *ids,
                           int ntok, float *embed, char *err, size_t errsz);

/* Rank nlab (1 to CLIPCL_STREETCLIP_MAX_LABELS) labels for one image:
 * img_emb (768 floats) and txt_embs (nlab, 768) are L2-normalised,
 * logits = exp(logit_scale) x image . text^T, softmax over the labels.
 * order receives the label indices sorted by probability (descending,
 * equal probabilities in ascending index order — torch.topk
 * semantics), probs the softmax probabilities label-indexed (the
 * caller pairs them through order). Returns 0, or -1 with err on bad
 * arguments. */
int clipcl_streetclip_rank(struct clipcl_streetclip *s, const float *img_emb,
                           const float *txt_embs, int nlab, int *order,
                           float *probs, char *err, size_t errsz);

#endif /* CLIPCL_STREETCLIP_H */
