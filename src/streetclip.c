/* SPDX-License-Identifier: Unlicense
 * streetclip.c — StreetCLIP (P7).
 *
 * StreetCLIP is CLIP ViT-L/14-336 fine-tuned for geolocalisation and
 * ships the same 592 HF CLIPModel tensors under the same names as
 * openai/clip-vit-large-patch14, in one torch-zip file. Everything
 * heavy already exists: the P4 vision tower loads it at size 336
 * (577 tokens), the P5 text tower and the P5 BPE tokenizer read the
 * same names, and the wsrc weight source opens either container. What
 * is new here is the composition and the zero-shot ranking:
 *
 *   image:  preprocess (336, P3) -> vision tower -> 768-float embed
 *   text:   BPE ids -> text tower -> 768-float embed
 *   rank:   both L2-normalised, exp(logit_scale) x image . text^T
 *           (the GEMM alpha), softmax over the labels, sorted
 *           (descending, equal probabilities in ascending index
 *           order — torch.topk semantics, as ops_topk implements)
 *
 * The softmax and the sort run on the host (nlab <= 64, in double):
 * the reference (tests/ref/make_streetclip_reference.py) computes
 * them in torch float32, and the P7 tolerance is the rank order plus
 * probabilities within 1e-3 (TODO section 6).
 */
#include "streetclip.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compat.h"
#include "text.h"
#include "tokenizer.h"
#include "vision.h"
#include "wsrc.h"

struct clipcl_streetclip {
    struct ops *ops;
    struct ocl_backend *ocl;
    struct clipcl_vision *vision; /* loaded at CLIPCL_STREETCLIP_SIZE */
    struct clipcl_text *text;
    struct clipcl_bpe *bpe;
    float logit_scale;
    /* rank scratch, grown to the largest nlab seen */
    cl_mem d_img;    /* (1, 768) normalised image embedding */
    cl_mem d_txt;    /* (cap, 768) normalised text embeddings */
    cl_mem d_logits; /* (cap) logits */
    int txt_cap;
};

struct clipcl_streetclip *
clipcl_rank_model_load(struct ops *o, const char *weights_path,
                       const char *vocab_path, const char *merges_path,
                       int size, char *err, size_t errsz)
{
    struct clipcl_streetclip *s;
    struct clipcl_wsrc *w;
    const void *t;
    float *v;

    if (!o || !weights_path || !vocab_path || !merges_path) {
        snprintf(err, errsz, "streetclip: null ops or path");
        return NULL;
    }
    if (size <= 0 || size % CLIPCL_VISION_PATCH) {
        snprintf(err, errsz,
                 "streetclip: size %d is not a positive multiple "
                 "of %d",
                 size, CLIPCL_VISION_PATCH);
        return NULL;
    }
    s = G_calloc(1, sizeof(*s));
    s->ops = o;
    s->ocl = o->ocl;

    s->vision = clipcl_vision_load(o, weights_path, size, err, errsz);
    if (!s->vision) {
        G_free(s);
        return NULL;
    }
    s->text = clipcl_text_load(o, weights_path, err, errsz);
    if (!s->text) {
        clipcl_streetclip_free(s);
        return NULL;
    }
    s->bpe = clipcl_bpe_load(vocab_path, merges_path, err, errsz);
    if (!s->bpe) {
        clipcl_streetclip_free(s);
        return NULL;
    }

    w = clipcl_wsrc_open(weights_path, err, errsz);
    if (!w) {
        clipcl_streetclip_free(s);
        return NULL;
    }
    t = clipcl_wsrc_find(w, "logit_scale");
    if (!t || clipcl_wsrc_numel(w, t) != 1) {
        snprintf(err, errsz, "streetclip: <%s> has no scalar logit_scale",
                 weights_path);
        clipcl_wsrc_close(w);
        clipcl_streetclip_free(s);
        return NULL;
    }
    v = clipcl_wsrc_read_f32(w, t);
    s->logit_scale = v[0];
    G_free(v);
    clipcl_wsrc_close(w);
    return s;
}

struct clipcl_streetclip *clipcl_streetclip_load(struct ops *o,
                                                 const char *weights_path,
                                                 const char *vocab_path,
                                                 const char *merges_path,
                                                 char *err, size_t errsz)
{
    return clipcl_rank_model_load(o, weights_path, vocab_path, merges_path,
                                  CLIPCL_STREETCLIP_SIZE, err, errsz);
}

void clipcl_streetclip_free(struct clipcl_streetclip *s)
{
    if (!s)
        return;
    clipcl_vision_free(s->vision);
    clipcl_text_free(s->text);
    clipcl_bpe_free(s->bpe);
    clipcl_streetclip_reset(s);
    G_free(s);
}

void clipcl_streetclip_reset(struct clipcl_streetclip *s)
{
    ocl_release(s->ocl, &s->d_img);
    ocl_release(s->ocl, &s->d_txt);
    ocl_release(s->ocl, &s->d_logits);
    s->txt_cap = 0;
}

struct ocl_backend *clipcl_streetclip_ocl(const struct clipcl_streetclip *s)
{
    return s ? s->ocl : NULL;
}

float clipcl_streetclip_logit_scale(const struct clipcl_streetclip *s)
{
    return s ? s->logit_scale : 0.0f;
}

int clipcl_streetclip_tokenize(struct clipcl_streetclip *s, const char *text,
                               int *ids, char *err, size_t errsz)
{
    if (!s || !text || !ids) {
        snprintf(err, errsz, "streetclip: null model, text or ids");
        return -1;
    }
    return clipcl_bpe_tokenize(s->bpe, text, ids, err, errsz);
}

int clipcl_streetclip_image(struct clipcl_streetclip *s, cl_mem img,
                            float *embed, const int *cap_idx, float **cap_out,
                            int ncap, char *err, size_t errsz)
{
    if (!s || !img) {
        snprintf(err, errsz, "streetclip: null model or img");
        return -1;
    }
    return clipcl_vision_run(s->vision, img, embed, cap_idx, cap_out, ncap, err,
                             errsz);
}

int clipcl_streetclip_text(struct clipcl_streetclip *s, const int *ids,
                           int ntok, float *embed, char *err, size_t errsz)
{
    if (!s || !ids || !embed || ntok < 1 || ntok > CLIPCL_TEXT_CONTEXT) {
        snprintf(err, errsz,
                 "streetclip: null model, ids or embed, or ntok %d "
                 "out of range",
                 ntok);
        return -1;
    }
    return clipcl_text_run(s->text, ids, ntok, embed, NULL, NULL, 0, err,
                           errsz);
}

int clipcl_streetclip_rank(struct clipcl_streetclip *s, const float *img_emb,
                           const float *txt_embs, int nlab, int *order,
                           float *probs, char *err, size_t errsz)
{
    struct opnd A, B, C;
    float *logits;
    double mx = -INFINITY, sum = 0.0;
    int i;

    if (!s || !img_emb || !txt_embs || !order || !probs) {
        snprintf(err, errsz, "streetclip: null argument");
        return -1;
    }
    if (nlab < 1 || nlab > CLIPCL_STREETCLIP_MAX_LABELS) {
        snprintf(err, errsz, "streetclip: nlab %d out of range (1..%d)", nlab,
                 CLIPCL_STREETCLIP_MAX_LABELS);
        return -1;
    }

    s->d_img = ocl_upload(s->ocl, img_emb, CLIPCL_TEXT_WIDTH * sizeof(float),
                          "streetclip image emb");
    ops_l2norm_rows(s->ops, 1, CLIPCL_TEXT_WIDTH, s->d_img, s->d_img,
                    CLIPCL_STREETCLIP_EPS);
    if (s->txt_cap < nlab) {
        ocl_release(s->ocl, &s->d_txt);
        ocl_release(s->ocl, &s->d_logits);
        s->d_txt =
            ocl_alloc(s->ocl, (size_t)nlab * CLIPCL_TEXT_WIDTH * sizeof(float),
                      "streetclip text embs");
        s->d_logits = ocl_alloc(s->ocl, (size_t)nlab * sizeof(float),
                                "streetclip logits");
        s->txt_cap = nlab;
    }
    ocl_write(s->ocl, s->d_txt, 0, txt_embs,
              (size_t)nlab * CLIPCL_TEXT_WIDTH * sizeof(float));
    ops_l2norm_rows(s->ops, nlab, CLIPCL_TEXT_WIDTH, s->d_txt, s->d_txt,
                    CLIPCL_STREETCLIP_EPS);

    /* logits = exp(logit_scale) x (img_n @ txt_n^T): one row, the
     * scale is the GEMM alpha (as in GeoCLIP's predict). */
    A = ops_mat(s->d_img, 0, CLIPCL_TEXT_WIDTH);
    B = ops_mat(s->d_txt, 0, CLIPCL_TEXT_WIDTH);
    C = ops_mat(s->d_logits, 0, nlab);
    ops_gemm(s->ops, 1, nlab, CLIPCL_TEXT_WIDTH, A, B, 1, C, 1, 1, NULL, 0,
             NULL, 0, expf(s->logit_scale), CLIPCL_ACT_NONE, 0.0f);

    logits = G_malloc((size_t)nlab * sizeof(float));
    ocl_read(s->ocl, s->d_logits, 0, logits, (size_t)nlab * sizeof(float));
    for (i = 0; i < nlab; i++)
        if ((double)logits[i] > mx)
            mx = (double)logits[i];
    for (i = 0; i < nlab; i++)
        sum += exp((double)logits[i] - mx);
    for (i = 0; i < nlab; i++)
        probs[i] = (float)(exp((double)logits[i] - mx) / sum);
    G_free(logits);
    ocl_release(s->ocl, &s->d_img);

    /* Insertion sort: probability descending, equal probabilities in
     * ascending index order (nlab <= 64). */
    for (i = 0; i < nlab; i++)
        order[i] = i;
    for (i = 1; i < nlab; i++) {
        int key = order[i];
        int j = i - 1;

        while (j >= 0 && (probs[order[j]] < probs[key] ||
                          (probs[order[j]] == probs[key] && order[j] > key))) {
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = key;
    }
    return 0;
}
