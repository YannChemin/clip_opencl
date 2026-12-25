/* SPDX-License-Identifier: Unlicense
 * text.c — the CLIP text tower (P5).
 *
 * The forward of tests/ref/make_reference.py:CLIPText.forward on the
 * P2 kernels, nothing else:
 *
 *   token-embedding rows gathered (embed_rows) + position embedding
 *   (axpby)                                      (T, 768)
 *   12 pre-norm causal blocks:
 *       x += out_proj(attn(LN1(x)))             attention, 12 heads of 64
 *       x += fc2(qgelu(fc1(LN2(x))))            MLP 768 -> 3072 -> 768
 *   final_layer_norm
 *   pooled at the end-token position (argmax of the ids, the legacy
 *   CLIP path), text_projection 768 -> 768, no bias
 *
 * Unlike the vision tower every Linear here has a bias, which the GEMM
 * epilogue adds; the attention is causal (query q attends to keys
 * k <= q). The residuals are the in-place GEMM (R == C) and the layer
 * norms out of place on the token buffer, as in vision.c. Weights that
 * only ever feed a GEMM as operand B go through ocl_upload_weight, so
 * precision=fp16 stores them as half; the token table (read by the
 * embed_rows kernel), the position embedding, the norms and the biases
 * stay float.
 */
#include "text.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compat.h"
#include "wsrc.h"

struct text_block {
    cl_mem ln1_g, ln1_b, ln2_g, ln2_b;
    cl_mem qw, qb, kw, kb, vw, vb, ow, ob;
    cl_mem fc1w, fc1b, fc2w, fc2b;
};

struct clipcl_text {
    struct ops *ops;
    struct ocl_backend *ocl;
    cl_mem tok_wt; /* (49408, 768), embed_rows operand: float */
    cl_mem pos_wt; /* (77, 768) */
    cl_mem final_g, final_b;
    cl_mem proj_wt; /* (768, 768) */
    struct text_block blk[CLIPCL_TEXT_BLOCKS];
    /* scratch */
    cl_mem x;         /* (77, 768) token buffer, residual target */
    cl_mem ln;        /* (77, 768) layer-norm output */
    cl_mem qkv;       /* (3, 77, 768) Q at 0, K at 77*768, V at 2*77*768 */
    cl_mem o_attn;    /* (77, 768) attention output, head-major in row */
    cl_mem h;         /* (77, 3072) MLP intermediate */
    cl_mem embed_dev; /* (768) */
};

/* One tensor of the weight file into a device buffer: want is the
 * element count the architecture fixes; weight != 0 uploads through
 * ocl_upload_weight (half with precision=fp16, GEMM operand B only). */
static int load_one(struct clipcl_text *t, struct clipcl_wsrc *w,
                    const char *name, long want, int weight, cl_mem *out,
                    char *err, size_t errsz)
{
    const void *ten = clipcl_wsrc_find(w, name);
    float *volatile h = NULL;
    jmp_buf jb, *outer = clipcl_jmp;
    long n;

    *out = NULL;
    if (!ten) {
        snprintf(err, errsz, "text: tensor <%s> not found", name);
        return -1;
    }
    n = clipcl_wsrc_numel(w, ten);
    if (n != want) {
        snprintf(err, errsz, "text: <%s> has %ld elements, expected %ld", name,
                 n, want);
        return -1;
    }
    if (setjmp(jb)) {
        clipcl_jmp = outer;
        G_free(h);
        snprintf(err, errsz, "%s", clipcl_errbuf);
        return -1;
    }
    clipcl_jmp = &jb;
    h = clipcl_wsrc_read_f32(w, ten);
    *out = weight ? ocl_upload_weight(t->ocl, h, (size_t)n, name)
                  : ocl_upload(t->ocl, h, (size_t)n * sizeof(float), name);
    clipcl_jmp = outer;
    G_free(h);
    return 0;
}

struct clipcl_text *clipcl_text_load(struct ops *o, const char *weights_path,
                                     char *err, size_t errsz)
{
#define W CLIPCL_TEXT_WIDTH
#define MLP CLIPCL_TEXT_MLP
#define CTX CLIPCL_TEXT_CONTEXT
    struct clipcl_text *t;
    struct clipcl_wsrc *w;
    char nm[160];
    int i;

    if (!o || !weights_path) {
        snprintf(err, errsz, "text: null ops or path");
        return NULL;
    }
    w = clipcl_wsrc_open(weights_path, err, errsz);
    if (!w)
        return NULL;

    t = G_calloc(1, sizeof(*t));
    t->ops = o;
    t->ocl = o->ocl;

    if (load_one(t, w, "text_model.embeddings.token_embedding.weight",
                 (long)CLIPCL_TEXT_VOCAB * W, 0, &t->tok_wt, err, errsz))
        goto fail;
    if (load_one(t, w, "text_model.embeddings.position_embedding.weight",
                 (long)CTX * W, 0, &t->pos_wt, err, errsz))
        goto fail;
    if (load_one(t, w, "text_model.final_layer_norm.weight", W, 0, &t->final_g,
                 err, errsz))
        goto fail;
    if (load_one(t, w, "text_model.final_layer_norm.bias", W, 0, &t->final_b,
                 err, errsz))
        goto fail;
    if (load_one(t, w, "text_projection.weight", (long)W * W, 1, &t->proj_wt,
                 err, errsz))
        goto fail;

    for (i = 0; i < CLIPCL_TEXT_BLOCKS; i++) {
        struct text_block *b = &t->blk[i];
        char pfx[64];

        snprintf(pfx, sizeof(pfx), "text_model.encoder.layers.%d.", i);
#define LOADB(fld, suf, want, wt)                                              \
    do {                                                                       \
        snprintf(nm, sizeof(nm), "%s" suf, pfx);                               \
        if (load_one(t, w, nm, want, wt, &b->fld, err, errsz))                 \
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

    t->x = ocl_alloc(t->ocl, (size_t)CTX * W * sizeof(float), "text tokens");
    t->ln = ocl_alloc(t->ocl, (size_t)CTX * W * sizeof(float),
                      "text layernorm out");
    t->qkv = ocl_alloc(t->ocl, 3 * (size_t)CTX * W * sizeof(float), "text qkv");
    t->o_attn = ocl_alloc(t->ocl, (size_t)CTX * W * sizeof(float),
                          "text attention out");
    t->h = ocl_alloc(t->ocl, (size_t)CTX * MLP * sizeof(float),
                     "text mlp intermediate");
    t->embed_dev = ocl_alloc(t->ocl, W * sizeof(float), "text embedding");
    return t;

fail:
    clipcl_wsrc_close(w);
    clipcl_text_free(t);
    return NULL;
#undef W
#undef MLP
#undef CTX
}

void clipcl_text_free(struct clipcl_text *t)
{
    int i;

    if (!t)
        return;
    ocl_release(t->ocl, &t->tok_wt);
    ocl_release(t->ocl, &t->pos_wt);
    ocl_release(t->ocl, &t->final_g);
    ocl_release(t->ocl, &t->final_b);
    ocl_release(t->ocl, &t->proj_wt);
    for (i = 0; i < CLIPCL_TEXT_BLOCKS; i++) {
        struct text_block *b = &t->blk[i];

        ocl_release(t->ocl, &b->ln1_g);
        ocl_release(t->ocl, &b->ln1_b);
        ocl_release(t->ocl, &b->ln2_g);
        ocl_release(t->ocl, &b->ln2_b);
        ocl_release(t->ocl, &b->qw);
        ocl_release(t->ocl, &b->qb);
        ocl_release(t->ocl, &b->kw);
        ocl_release(t->ocl, &b->kb);
        ocl_release(t->ocl, &b->vw);
        ocl_release(t->ocl, &b->vb);
        ocl_release(t->ocl, &b->ow);
        ocl_release(t->ocl, &b->ob);
        ocl_release(t->ocl, &b->fc1w);
        ocl_release(t->ocl, &b->fc1b);
        ocl_release(t->ocl, &b->fc2w);
        ocl_release(t->ocl, &b->fc2b);
    }
    ocl_release(t->ocl, &t->x);
    ocl_release(t->ocl, &t->ln);
    ocl_release(t->ocl, &t->qkv);
    ocl_release(t->ocl, &t->o_attn);
    ocl_release(t->ocl, &t->h);
    ocl_release(t->ocl, &t->embed_dev);
    G_free(t);
}

struct ocl_backend *clipcl_text_ocl(const struct clipcl_text *t)
{
    return t ? t->ocl : NULL;
}

int clipcl_text_run(struct clipcl_text *t, const int *ids, int ntok,
                    float *embed, const int *cap_idx, float **cap_out, int ncap,
                    char *err, size_t errsz)
{
    struct ops *o = t->ops;
    const int W = CLIPCL_TEXT_WIDTH;
    const long qoff = (long)CLIPCL_TEXT_CONTEXT * W;
    cl_mem ids_buf;
    int i, c, eot = 0;

    if (!t || !ids) {
        snprintf(err, errsz, "text: null tower or ids");
        return -1;
    }
    if (ntok < 1 || ntok > CLIPCL_TEXT_CONTEXT) {
        snprintf(err, errsz, "text: %d tokens, expected 1..%d", ntok,
                 CLIPCL_TEXT_CONTEXT);
        return -1;
    }
    if (ncap < 0 || (ncap && (!cap_idx || !cap_out))) {
        snprintf(err, errsz, "text: bad capture arguments");
        return -1;
    }
    for (c = 0; c < ncap; c++)
        if (cap_idx[c] < 0 || cap_idx[c] >= CLIPCL_TEXT_BLOCKS) {
            snprintf(err, errsz, "text: block index %d out of range",
                     cap_idx[c]);
            return -1;
        }
    /* torch.argmax semantics: the first occurrence of the largest id. */
    for (i = 1; i < ntok; i++)
        if (ids[i] > ids[eot])
            eot = i;

    /* The token rows gathered into x, then + the position embedding
     * (bmod = n: the first ntok rows of the position matrix). */
    ids_buf =
        ocl_upload(t->ocl, ids, (size_t)ntok * sizeof(cl_int), "text ids");
    ops_embed_rows(o, t->tok_wt, ids_buf, t->x, ntok, W);
    ocl_release(t->ocl, &ids_buf);
    ops_axpby(o, t->x, t->x, 1.0f, t->pos_wt, 1.0f, (long)ntok * W,
              (int)((long)ntok * W));

    for (i = 0; i < CLIPCL_TEXT_BLOCKS; i++) {
        const struct text_block *b = &t->blk[i];

        /* x += out_proj(attn(LN1(x))): Q/K/V share one buffer, the
         * attention kernel reads the heads packed in each row and is
         * causal: query q attends to keys k <= q. */
        ops_layernorm(o, ntok, W, t->x, t->ln, b->ln1_g, b->ln1_b,
                      CLIPCL_TEXT_EPS, CLIPCL_ACT_NONE, 0);
        ops_linear(o, ntok, W, W, t->ln, 0, b->qw, b->qb, t->qkv, 0,
                   CLIPCL_ACT_NONE, 0, 0);
        ops_linear(o, ntok, W, W, t->ln, 0, b->kw, b->kb, t->qkv, qoff,
                   CLIPCL_ACT_NONE, 0, 0);
        ops_linear(o, ntok, W, W, t->ln, 0, b->vw, b->vb, t->qkv, 2 * qoff,
                   CLIPCL_ACT_NONE, 0, 0);
        ops_attention(o, ops_mat(t->qkv, 0, W), ops_mat(t->qkv, qoff, W),
                      ops_mat(t->qkv, 2 * qoff, W), ops_mat(t->o_attn, 0, W),
                      ntok, ntok, CLIPCL_TEXT_HEADS, CLIPCL_TEXT_HEAD_DIM,
                      CLIPCL_TEXT_ATTN_SCALE, NULL, 1);
        ops_linear(o, ntok, W, W, t->o_attn, 0, b->ow, b->ob, t->x, 0,
                   CLIPCL_ACT_NONE, 0, 1);

        /* x += fc2(qgelu(fc1(LN2(x)))) */
        ops_layernorm(o, ntok, W, t->x, t->ln, b->ln2_g, b->ln2_b,
                      CLIPCL_TEXT_EPS, CLIPCL_ACT_NONE, 0);
        ops_linear(o, ntok, W, CLIPCL_TEXT_MLP, t->ln, 0, b->fc1w, b->fc1b,
                   t->h, 0, CLIPCL_ACT_QGELU, 0, 0);
        ops_linear(o, ntok, CLIPCL_TEXT_MLP, W, t->h, 0, b->fc2w, b->fc2b, t->x,
                   0, CLIPCL_ACT_NONE, 0, 1);

        /* The block output after both residuals, as the P0-style
         * dumps capture it. */
        for (c = 0; c < ncap; c++)
            if (cap_idx[c] == i)
                ocl_read(t->ocl, t->x, 0, cap_out[c],
                         (size_t)ntok * W * sizeof(float));
    }

    /* final_layer_norm on every row; the projection reads the
     * end-token row straight out of it (xoff). */
    ops_layernorm(o, ntok, W, t->x, t->ln, t->final_g, t->final_b,
                  CLIPCL_TEXT_EPS, CLIPCL_ACT_NONE, 0);
    ops_linear(o, 1, W, W, t->ln, (long)eot * W, t->proj_wt, NULL, t->embed_dev,
               0, CLIPCL_ACT_NONE, 0, 0);
    if (embed)
        ocl_read(t->ocl, t->embed_dev, 0, embed, W * sizeof(float));
    return 0;
}