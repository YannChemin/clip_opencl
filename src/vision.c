/* SPDX-License-Identifier: Unlicense
 * vision.c — the CLIP ViT-L/14 vision tower (P4).
 *
 * The forward of tests/ref/make_reference.py:CLIPVision.forward on the
 * P2 kernels, nothing else:
 *
 *   patch-embed conv (unfold + GEMM, no bias)   (3, S, S) -> (1024, L)
 *   class token in row 0, patches transposed    -> (257, 1024)
 *   + position embedding (axpby)
 *   pre_layrnorm (LayerNorm, eps 1e-5)
 *   24 pre-norm blocks:
 *       x += out_proj(attn(LN1(x)))             attention, 16 heads of 64
 *       x += fc2(qgelu(fc1(LN2(x))))            MLP 1024 -> 4096 -> 1024
 *   post_layernorm on the class token
 *   visual_projection 1024 -> 768, no bias
 *
 * The residuals are the in-place GEMM (R == C), the position add is an
 * axpby with bmod = n, and the layer norms run in place: every element
 * is read by the work-item that writes it, before the write (see
 * kernels.cl). Weights that only ever feed a GEMM as operand B go
 * through ocl_upload_weight, so precision=fp16 stores them as half;
 * everything else (norm gains, class/position embeddings, the
 * patch-conv operand A) stays float.
 */
#include "vision.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compat.h"
#include "wsrc.h"

struct vision_block {
    cl_mem ln1_g, ln1_b, ln2_g, ln2_b;
    cl_mem qw, qb, kw, kb, vw, vb, ow, ob;
    cl_mem fc1w, fc1b, fc2w, fc2b;
};

struct clipcl_vision {
    struct ops *ops;
    struct ocl_backend *ocl;
    int size;         /* input side, 224 or 336 */
    int L;            /* patches per side squared: 256 or 576 */
    int NT;           /* L + 1 tokens */
    cl_mem class_emb; /* (1024) */
    cl_mem patch_wt;  /* (1024, 3 * 14 * 14), GEMM operand A: float */
    cl_mem pos_wt;    /* (NT, 1024) */
    cl_mem pre_g, pre_b, post_g, post_b;
    cl_mem proj_wt; /* (768, 1024) */
    struct vision_block blk[CLIPCL_VISION_BLOCKS];
    /* scratch */
    cl_mem patch;     /* (1024, L) channel-major conv output */
    cl_mem x;         /* (NT, 1024) token buffer, residual target */
    cl_mem ln;        /* (NT, 1024) layer-norm output */
    cl_mem qkv;       /* (3, NT, 1024) Q at 0, K at NT*1024, V at 2*NT*1024 */
    cl_mem o_attn;    /* (NT, 1024) attention output, head-major in row */
    cl_mem h;         /* (NT, 4096) MLP intermediate */
    cl_mem embed_dev; /* (768) */
};

/* One tensor of the weight file into a device buffer: want is the
 * element count the architecture fixes; weight != 0 uploads through
 * ocl_upload_weight (half with precision=fp16, GEMM operand B only). */
static int load_one(struct clipcl_vision *v, struct clipcl_wsrc *w,
                    const char *name, long want, int weight, cl_mem *out,
                    char *err, size_t errsz)
{
    const void *t = clipcl_wsrc_find(w, name);
    float *volatile h = NULL;
    jmp_buf jb, *outer = clipcl_jmp;
    long n;

    *out = NULL;
    if (!t) {
        snprintf(err, errsz, "vision: tensor <%s> not found", name);
        return -1;
    }
    n = clipcl_wsrc_numel(w, t);
    if (n != want) {
        snprintf(err, errsz, "vision: <%s> has %ld elements, expected %ld",
                 name, n, want);
        return -1;
    }
    if (setjmp(jb)) {
        clipcl_jmp = outer;
        G_free(h);
        snprintf(err, errsz, "%s", clipcl_errbuf);
        return -1;
    }
    clipcl_jmp = &jb;
    h = clipcl_wsrc_read_f32(w, t);
    *out = weight ? ocl_upload_weight(v->ocl, h, (size_t)n, name)
                  : ocl_upload(v->ocl, h, (size_t)n * sizeof(float), name);
    clipcl_jmp = outer;
    G_free(h);
    return 0;
}

struct clipcl_vision *clipcl_vision_load(struct ops *o,
                                         const char *weights_path, int size,
                                         char *err, size_t errsz)
{
#define W CLIPCL_VISION_WIDTH
#define MLP CLIPCL_VISION_MLP
    struct clipcl_vision *v;
    struct clipcl_wsrc *w;
    char nm[160];
    int i;

    if (!o || !weights_path) {
        snprintf(err, errsz, "vision: null ops or path");
        return NULL;
    }
    if (size <= 0 || size % CLIPCL_VISION_PATCH) {
        snprintf(err, errsz, "vision: size %d is not a positive multiple of %d",
                 size, CLIPCL_VISION_PATCH);
        return NULL;
    }
    w = clipcl_wsrc_open(weights_path, err, errsz);
    if (!w)
        return NULL;

    v = G_calloc(1, sizeof(*v));
    v->ops = o;
    v->ocl = o->ocl;
    v->size = size;
    v->L = (size / CLIPCL_VISION_PATCH) * (size / CLIPCL_VISION_PATCH);
    v->NT = v->L + 1;

    if (load_one(v, w, "vision_model.embeddings.class_embedding", W, 0,
                 &v->class_emb, err, errsz))
        goto fail;
    if (load_one(v, w, "vision_model.embeddings.patch_embedding.weight",
                 (long)W * 3 * CLIPCL_VISION_PATCH * CLIPCL_VISION_PATCH, 0,
                 &v->patch_wt, err, errsz))
        goto fail;
    if (load_one(v, w, "vision_model.embeddings.position_embedding.weight",
                 (long)v->NT * W, 0, &v->pos_wt, err, errsz))
        goto fail;
    if (load_one(v, w, "vision_model.pre_layrnorm.weight", W, 0, &v->pre_g, err,
                 errsz))
        goto fail;
    if (load_one(v, w, "vision_model.pre_layrnorm.bias", W, 0, &v->pre_b, err,
                 errsz))
        goto fail;
    if (load_one(v, w, "vision_model.post_layernorm.weight", W, 0, &v->post_g,
                 err, errsz))
        goto fail;
    if (load_one(v, w, "vision_model.post_layernorm.bias", W, 0, &v->post_b,
                 err, errsz))
        goto fail;
    if (load_one(v, w, "visual_projection.weight", (long)CLIPCL_VISION_PROJ * W,
                 1, &v->proj_wt, err, errsz))
        goto fail;

    for (i = 0; i < CLIPCL_VISION_BLOCKS; i++) {
        struct vision_block *b = &v->blk[i];
        char pfx[64];

        snprintf(pfx, sizeof(pfx), "vision_model.encoder.layers.%d.", i);
#define LOADB(fld, suf, want, wt)                                              \
    do {                                                                       \
        snprintf(nm, sizeof(nm), "%s" suf, pfx);                               \
        if (load_one(v, w, nm, want, wt, &b->fld, err, errsz))                 \
            goto fail;                                                         \
    } while (0)
        LOADB(ln1_g, "layer_norm1.weight", W, 0);
        LOADB(ln1_b, "layer_norm1.bias", W, 0);
        LOADB(ln2_g, "layer_norm2.weight", W, 0);
        LOADB(ln2_b, "layer_norm2.bias", W, 0);
        LOADB(qw, "self_attn.q_proj.weight", (long)W * W, 1);
        LOADB(qb, "self_attn.q_proj.bias", W, 0);
        LOADB(kw, "self_attn.k_proj.weight", (long)W * W, 1);
        LOADB(kb, "self_attn.k_proj.bias", W, 0);
        LOADB(vw, "self_attn.v_proj.weight", (long)W * W, 1);
        LOADB(vb, "self_attn.v_proj.bias", W, 0);
        LOADB(ow, "self_attn.out_proj.weight", (long)W * W, 1);
        LOADB(ob, "self_attn.out_proj.bias", W, 0);
        LOADB(fc1w, "mlp.fc1.weight", (long)MLP * W, 1);
        LOADB(fc1b, "mlp.fc1.bias", MLP, 0);
        LOADB(fc2w, "mlp.fc2.weight", (long)W * MLP, 1);
        LOADB(fc2b, "mlp.fc2.bias", W, 0);
#undef LOADB
    }
    clipcl_wsrc_close(w);

    v->patch = ocl_alloc(v->ocl, (size_t)W * v->L * sizeof(float),
                         "vision patch-embed out");
    v->x =
        ocl_alloc(v->ocl, (size_t)v->NT * W * sizeof(float), "vision tokens");
    v->ln = ocl_alloc(v->ocl, (size_t)v->NT * W * sizeof(float),
                      "vision layernorm out");
    v->qkv =
        ocl_alloc(v->ocl, 3 * (size_t)v->NT * W * sizeof(float), "vision qkv");
    v->o_attn = ocl_alloc(v->ocl, (size_t)v->NT * W * sizeof(float),
                          "vision attention out");
    v->h = ocl_alloc(v->ocl, (size_t)v->NT * MLP * sizeof(float),
                     "vision mlp intermediate");
    v->embed_dev = ocl_alloc(v->ocl, CLIPCL_VISION_PROJ * sizeof(float),
                             "vision embedding");
    return v;

fail:
    clipcl_wsrc_close(w);
    clipcl_vision_free(v);
    return NULL;
#undef W
#undef MLP
}

void clipcl_vision_free(struct clipcl_vision *v)
{
    int i;

    if (!v)
        return;
    ocl_release(v->ocl, &v->class_emb);
    ocl_release(v->ocl, &v->patch_wt);
    ocl_release(v->ocl, &v->pos_wt);
    ocl_release(v->ocl, &v->pre_g);
    ocl_release(v->ocl, &v->pre_b);
    ocl_release(v->ocl, &v->post_g);
    ocl_release(v->ocl, &v->post_b);
    ocl_release(v->ocl, &v->proj_wt);
    for (i = 0; i < CLIPCL_VISION_BLOCKS; i++) {
        struct vision_block *b = &v->blk[i];

        ocl_release(v->ocl, &b->ln1_g);
        ocl_release(v->ocl, &b->ln1_b);
        ocl_release(v->ocl, &b->ln2_g);
        ocl_release(v->ocl, &b->ln2_b);
        ocl_release(v->ocl, &b->qw);
        ocl_release(v->ocl, &b->qb);
        ocl_release(v->ocl, &b->kw);
        ocl_release(v->ocl, &b->kb);
        ocl_release(v->ocl, &b->vw);
        ocl_release(v->ocl, &b->vb);
        ocl_release(v->ocl, &b->ow);
        ocl_release(v->ocl, &b->ob);
        ocl_release(v->ocl, &b->fc1w);
        ocl_release(v->ocl, &b->fc1b);
        ocl_release(v->ocl, &b->fc2w);
        ocl_release(v->ocl, &b->fc2b);
    }
    ocl_release(v->ocl, &v->patch);
    ocl_release(v->ocl, &v->x);
    ocl_release(v->ocl, &v->ln);
    ocl_release(v->ocl, &v->qkv);
    ocl_release(v->ocl, &v->o_attn);
    ocl_release(v->ocl, &v->h);
    ocl_release(v->ocl, &v->embed_dev);
    G_free(v);
}

int clipcl_vision_size(const struct clipcl_vision *v)
{
    return v ? v->size : 0;
}

struct ocl_backend *clipcl_vision_ocl(const struct clipcl_vision *v)
{
    return v ? v->ocl : NULL;
}

int clipcl_vision_run(struct clipcl_vision *v, cl_mem img, float *embed,
                      const int *cap_idx, float **cap_out, int ncap, char *err,
                      size_t errsz)
{
    struct ops *o = v->ops;
    const int W = CLIPCL_VISION_WIDTH, NT = v->NT, L = v->L;
    const long qoff = (long)NT * W;
    int i, c;

    if (!v || !img) {
        snprintf(err, errsz, "vision: null tower or input");
        return -1;
    }
    if (ncap < 0 || (ncap && (!cap_idx || !cap_out))) {
        snprintf(err, errsz, "vision: bad capture arguments");
        return -1;
    }
    for (c = 0; c < ncap; c++)
        if (cap_idx[c] < 0 || cap_idx[c] >= CLIPCL_VISION_BLOCKS) {
            snprintf(err, errsz, "vision: block index %d out of range",
                     cap_idx[c]);
            return -1;
        }

    /* Patch-embed conv: (3, size, size) -> (1024, L), no bias. */
    ops_patch_embed(o, img, 3, v->size, v->size, v->patch_wt, W,
                    CLIPCL_VISION_PATCH, CLIPCL_VISION_PATCH, v->patch);

    /* Token buffer: row 0 the class embedding, rows 1..L the patches
     * transposed from channel-major, then + the position embedding
     * (bmod = n: the full matrix, one row per token). */
    ops_act(o, v->class_emb, v->x, W, CLIPCL_ACT_NONE, 0);
    ops_transpose2d(o, v->patch, v->x, W, L, 1, W);
    ops_axpby(o, v->x, v->x, 1.0f, v->pos_wt, 1.0f, (long)NT * W, NT * W);

    /* pre_layrnorm, in place. */
    ops_layernorm(o, NT, W, v->x, v->x, v->pre_g, v->pre_b, CLIPCL_VISION_EPS,
                  CLIPCL_ACT_NONE, 0);

    for (i = 0; i < CLIPCL_VISION_BLOCKS; i++) {
        const struct vision_block *b = &v->blk[i];

        /* x += out_proj(attn(LN1(x))): Q/K/V share one buffer, the
         * attention kernel reads the heads packed in each row. */
        ops_layernorm(o, NT, W, v->x, v->ln, b->ln1_g, b->ln1_b,
                      CLIPCL_VISION_EPS, CLIPCL_ACT_NONE, 0);
        ops_linear(o, NT, W, W, v->ln, 0, b->qw, b->qb, v->qkv, 0,
                   CLIPCL_ACT_NONE, 0, 0);
        ops_linear(o, NT, W, W, v->ln, 0, b->kw, b->kb, v->qkv, qoff,
                   CLIPCL_ACT_NONE, 0, 0);
        ops_linear(o, NT, W, W, v->ln, 0, b->vw, b->vb, v->qkv, 2 * qoff,
                   CLIPCL_ACT_NONE, 0, 0);
        ops_attention(o, ops_mat(v->qkv, 0, W), ops_mat(v->qkv, qoff, W),
                      ops_mat(v->qkv, 2 * qoff, W), ops_mat(v->o_attn, 0, W),
                      NT, NT, CLIPCL_VISION_HEADS, CLIPCL_VISION_HEAD_DIM,
                      CLIPCL_VISION_ATTN_SCALE, NULL, 0);
        ops_linear(o, NT, W, W, v->o_attn, 0, b->ow, b->ob, v->x, 0,
                   CLIPCL_ACT_NONE, 0, 1);

        /* x += fc2(qgelu(fc1(LN2(x)))) */
        ops_layernorm(o, NT, W, v->x, v->ln, b->ln2_g, b->ln2_b,
                      CLIPCL_VISION_EPS, CLIPCL_ACT_NONE, 0);
        ops_linear(o, NT, W, CLIPCL_VISION_MLP, v->ln, 0, b->fc1w, b->fc1b,
                   v->h, 0, CLIPCL_ACT_QGELU, 0, 0);
        ops_linear(o, NT, CLIPCL_VISION_MLP, W, v->h, 0, b->fc2w, b->fc2b, v->x,
                   0, CLIPCL_ACT_NONE, 0, 1);

        /* The golden dumps capture the block output after both
         * residuals. */
        for (c = 0; c < ncap; c++)
            if (cap_idx[c] == i)
                ocl_read(v->ocl, v->x, 0, cap_out[c],
                         (size_t)NT * W * sizeof(float));
    }

    /* post_layernorm on the class token (row 0), then the projection. */
    ops_layernorm(o, 1, W, v->x, v->ln, v->post_g, v->post_b, CLIPCL_VISION_EPS,
                  CLIPCL_ACT_NONE, 0);
    ops_linear(o, 1, W, CLIPCL_VISION_PROJ, v->ln, 0, v->proj_wt, NULL,
               v->embed_dev, 0, CLIPCL_ACT_NONE, 0, 0);
    if (embed)
        ocl_read(v->ocl, v->embed_dev, 0, embed,
                 CLIPCL_VISION_PROJ * sizeof(float));
    return 0;
}