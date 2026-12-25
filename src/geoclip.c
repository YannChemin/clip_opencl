/* SPDX-License-Identifier: Unlicense
 * geoclip.c — the GeoCLIP heads (P6).
 *
 * The forward of tests/ref/make_reference.py (the geo-clip sources) on
 * the P2 kernels, nothing else:
 *
 *   image head:  emb (768) -> Linear 768->768 ReLU -> Linear 768->512
 *   location encoder (n points, lat/lon degrees):
 *       Equal Earth projection (host, see geo_equal_earth)   -> (n, 2)
 *       three capsules (sigma 1, 16, 256), each:
 *           rff (the P2 kernel): cat(cos, sin)(2 pi V b^T)    -> (n, 512)
 *           Linear 512->1024 ReLU -> 1024->1024 ReLU -> 1024->1024 ReLU
 *           head Linear 1024->512
 *       the three head outputs summed (residual GEMM, R == C)
 *   geolocate:   image feature and gallery L2-normalised,
 *                exp(logit_scale) x image . gallery^T (the GEMM alpha),
 *                softmax over the gallery, top-k (the P2 kernel)
 *
 * The Equal Earth projection runs on the host (the coordinates come
 * from the gallery CSV; it is a trivial O(n) map and keeps the device
 * path to the rff and the GEMMs). Weights that only ever feed a GEMM as
 * operand B go through ocl_upload_weight, so precision=fp16 stores them
 * as half; the biases and the RFF frequency matrices (read by the rff
 * kernel, not a GEMM) stay float.
 */
#include "geoclip.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compat.h"
#include "pth_loader.h"
#include "sha256.h"

/* Equal Earth projection constants (geo-clip location_encoder.py). */
#define GEO_A1 1.340264
#define GEO_A2 (-0.081106)
#define GEO_A3 0.000893
#define GEO_A4 0.003796
#define GEO_SF 66.50336
#define GEO_PI 3.14159265358979323846

struct geo_capsule {
    cl_mem b; /* (256, 2) RFF frequencies: read by the rff kernel, float */
    cl_mem l1w, l1b; /* 512 -> 1024 */
    cl_mem l2w, l2b; /* 1024 -> 1024 */
    cl_mem l3w, l3b; /* 1024 -> 1024 */
    cl_mem hw, hb;   /* head 1024 -> 512 */
};

struct clipcl_geoclip {
    struct ops *ops;
    struct ocl_backend *ocl;
    cl_mem mlp1w, mlp1b, mlp2w, mlp2b; /* image head */
    struct geo_capsule cap[CLIPCL_GEO_CAPS];
    float logit_scale;
    /* location-encoder scratch, sized to scratch_cap points */
    cl_mem ee, rff, lin_a, lin_b;
    int scratch_cap;
    cl_mem img_buf; /* image-head intermediate (768) */
    cl_mem logits;  /* predict logits, grown to ng */
    int logits_cap;
};

/* The Equal Earth projection of geo-clip's equal_earth_projection, in
 * double (the reference runs float32; the difference is a fraction of a
 * ULP, far inside the P6 tolerances). coords (n, 2) lat/lon degrees in,
 * ee (n, 2) projected out. */
static void geo_equal_earth(const float *coords, int n, float *ee)
{
    const double r3 = sqrt(3.0);
    const double d2r = GEO_PI / 180.0;
    int i;

    for (i = 0; i < n; i++) {
        double lat = (double)coords[2 * i] * d2r;
        double lon = (double)coords[2 * i + 1] * d2r;
        double st = (r3 / 2.0) * sin(lat);
        double th = asin(st);
        double th2 = th * th, th3 = th2 * th, th6 = th3 * th3;
        double th7 = th6 * th, th8 = th6 * th2, th9 = th8 * th;
        double den = 3.0 * (9.0 * GEO_A4 * th8 + 7.0 * GEO_A3 * th6 +
                            3.0 * GEO_A2 * th2 + GEO_A1);
        double x = (2.0 * r3 * lon * cos(th)) / den;
        double y = GEO_A4 * th9 + GEO_A3 * th7 + GEO_A2 * th3 + GEO_A1 * th;

        ee[2 * i] = (float)(x * GEO_SF / 180.0);
        ee[2 * i + 1] = (float)(y * GEO_SF / 180.0);
    }
}

static void geo_ensure_scratch(struct clipcl_geoclip *g, int n)
{
    if (g->scratch_cap >= n)
        return;
    ocl_release(g->ocl, &g->ee);
    ocl_release(g->ocl, &g->rff);
    ocl_release(g->ocl, &g->lin_a);
    ocl_release(g->ocl, &g->lin_b);
    g->ee = ocl_alloc(g->ocl, (size_t)n * 2 * sizeof(float), "geo ee");
    g->rff = ocl_alloc(g->ocl, (size_t)n * 2 * CLIPCL_GEO_RFF * sizeof(float),
                       "geo rff");
    g->lin_a = ocl_alloc(g->ocl, (size_t)n * 1024 * sizeof(float), "geo lin a");
    g->lin_b = ocl_alloc(g->ocl, (size_t)n * 1024 * sizeof(float), "geo lin b");
    g->scratch_cap = n;
}

/* The three capsules over already-projected coordinates ee (n, 2),
 * summing their heads into feat (n, 512). */
static void geo_capsules_dev(struct clipcl_geoclip *g, cl_mem ee, int n,
                             cl_mem feat)
{
    struct ops *o = g->ops;
    int i;

    geo_ensure_scratch(g, n);
    for (i = 0; i < CLIPCL_GEO_CAPS; i++) {
        const struct geo_capsule *c = &g->cap[i];

        ops_rff(o, ee, c->b, g->rff, n, CLIPCL_GEO_RFF);
        ops_linear(o, n, 512, 1024, g->rff, 0, c->l1w, c->l1b, g->lin_a, 0,
                   CLIPCL_ACT_RELU, 0.0f, 0);
        ops_linear(o, n, 1024, 1024, g->lin_a, 0, c->l2w, c->l2b, g->lin_b, 0,
                   CLIPCL_ACT_RELU, 0.0f, 0);
        ops_linear(o, n, 1024, 1024, g->lin_b, 0, c->l3w, c->l3b, g->lin_a, 0,
                   CLIPCL_ACT_RELU, 0.0f, 0);
        /* The head of capsule 0 writes feat, the others add to it. */
        ops_linear(o, n, 1024, 512, g->lin_a, 0, c->hw, c->hb, feat, 0,
                   CLIPCL_ACT_NONE, 0.0f, i > 0);
    }
}

/* One tensor of a torch-zip checkpoint into a device buffer: want is
 * the element count the architecture fixes; weight != 0 uploads through
 * ocl_upload_weight (half with precision=fp16, GEMM operand B only). */
static int load_one(struct clipcl_geoclip *g, struct pth_file *pf,
                    const char *name, long want, int weight, cl_mem *out,
                    char *err, size_t errsz)
{
    const struct pth_tensor *t = pth_find(pf, name);
    float *volatile h = NULL;
    jmp_buf jb, *outer = clipcl_jmp;

    *out = NULL;
    if (!t) {
        snprintf(err, errsz, "geoclip: tensor <%s> not found", name);
        return -1;
    }
    if (pth_numel(t) != want) {
        snprintf(err, errsz, "geoclip: <%s> has %ld elements, expected %ld",
                 name, pth_numel(t), want);
        return -1;
    }
    if (setjmp(jb)) {
        clipcl_jmp = outer;
        G_free(h);
        snprintf(err, errsz, "%s", clipcl_errbuf);
        return -1;
    }
    clipcl_jmp = &jb;
    h = pth_read_f32(pf, t);
    *out = weight ? ocl_upload_weight(g->ocl, h, (size_t)want, name)
                  : ocl_upload(g->ocl, h, (size_t)want * sizeof(float), name);
    clipcl_jmp = outer;
    G_free(h);
    return 0;
}

static int can_open(const char *path, const char *what, char *err, size_t errsz)
{
    FILE *f = fopen(path, "rb");

    if (!f) {
        snprintf(err, errsz, "geoclip: cannot open %s <%s>", what, path);
        return -1;
    }
    fclose(f);
    return 0;
}

struct clipcl_geoclip *clipcl_geoclip_load(struct ops *o, const char *mlp_path,
                                           const char *locenc_path,
                                           const char *logit_path, char *err,
                                           size_t errsz)
{
    struct clipcl_geoclip *g;
    struct pth_file pf;
    int i;

    if (!o || !mlp_path || !locenc_path || !logit_path) {
        snprintf(err, errsz, "geoclip: null ops or path");
        return NULL;
    }
    if (can_open(mlp_path, "image MLP", err, errsz) ||
        can_open(locenc_path, "location encoder", err, errsz) ||
        can_open(logit_path, "logit scale", err, errsz))
        return NULL;

    g = G_calloc(1, sizeof(*g));
    g->ops = o;
    g->ocl = o->ocl;

    pth_open(&pf, mlp_path);
    if (load_one(g, &pf, "0.weight", 768L * 768, 1, &g->mlp1w, err, errsz) ||
        load_one(g, &pf, "0.bias", 768, 0, &g->mlp1b, err, errsz) ||
        load_one(g, &pf, "2.weight", 512L * 768, 1, &g->mlp2w, err, errsz) ||
        load_one(g, &pf, "2.bias", 512, 0, &g->mlp2b, err, errsz)) {
        pth_close(&pf);
        clipcl_geoclip_free(g);
        return NULL;
    }
    pth_close(&pf);

    pth_open(&pf, locenc_path);
    for (i = 0; i < CLIPCL_GEO_CAPS; i++) {
        struct geo_capsule *c = &g->cap[i];
        char nm[64];

#define LOADC(fld, suf, want, wt)                                              \
    do {                                                                       \
        snprintf(nm, sizeof(nm), "LocEnc%d." suf, i);                          \
        if (load_one(g, &pf, nm, want, wt, &c->fld, err, errsz))               \
            goto fail;                                                         \
    } while (0)
        LOADC(b, "capsule.0.b", 256L * 2, 0);
        LOADC(l1w, "capsule.1.weight", 1024L * 512, 1);
        LOADC(l1b, "capsule.1.bias", 1024, 0);
        LOADC(l2w, "capsule.3.weight", 1024L * 1024, 1);
        LOADC(l2b, "capsule.3.bias", 1024, 0);
        LOADC(l3w, "capsule.5.weight", 1024L * 1024, 1);
        LOADC(l3b, "capsule.5.bias", 1024, 0);
        LOADC(hw, "head.0.weight", 512L * 1024, 1);
        LOADC(hb, "head.0.bias", 512, 0);
#undef LOADC
    }
    pth_close(&pf);

    pth_open(&pf, logit_path);
    {
        const struct pth_tensor *t = pth_find(&pf, PTH_BARE_NAME);

        if (!t) {
            snprintf(err, errsz, "geoclip: <%s> has no bare tensor",
                     logit_path);
            pth_close(&pf);
            clipcl_geoclip_free(g);
            return NULL;
        }
        g->logit_scale = pth_read_scalar_f32(&pf, t);
    }
    pth_close(&pf);
    return g;

fail:
    pth_close(&pf);
    clipcl_geoclip_free(g);
    return NULL;
}

void clipcl_geoclip_free(struct clipcl_geoclip *g)
{
    int i;

    if (!g)
        return;
    ocl_release(g->ocl, &g->mlp1w);
    ocl_release(g->ocl, &g->mlp1b);
    ocl_release(g->ocl, &g->mlp2w);
    ocl_release(g->ocl, &g->mlp2b);
    for (i = 0; i < CLIPCL_GEO_CAPS; i++) {
        struct geo_capsule *c = &g->cap[i];

        ocl_release(g->ocl, &c->b);
        ocl_release(g->ocl, &c->l1w);
        ocl_release(g->ocl, &c->l1b);
        ocl_release(g->ocl, &c->l2w);
        ocl_release(g->ocl, &c->l2b);
        ocl_release(g->ocl, &c->l3w);
        ocl_release(g->ocl, &c->l3b);
        ocl_release(g->ocl, &c->hw);
        ocl_release(g->ocl, &c->hb);
    }
    clipcl_geoclip_reset(g);
    G_free(g);
}

void clipcl_geoclip_reset(struct clipcl_geoclip *g)
{
    ocl_release(g->ocl, &g->ee);
    ocl_release(g->ocl, &g->rff);
    ocl_release(g->ocl, &g->lin_a);
    ocl_release(g->ocl, &g->lin_b);
    ocl_release(g->ocl, &g->img_buf);
    ocl_release(g->ocl, &g->logits);
    g->scratch_cap = 0;
    g->logits_cap = 0;
}

struct ocl_backend *clipcl_geoclip_ocl(const struct clipcl_geoclip *g)
{
    return g ? g->ocl : NULL;
}

int clipcl_geoclip_image_head(struct clipcl_geoclip *g, const float *emb,
                              float *out, char *err, size_t errsz)
{
    cl_mem d_emb;

    if (!g || !emb || !out) {
        snprintf(err, errsz, "geoclip: null model, emb or out");
        return -1;
    }
    if (!g->img_buf)
        g->img_buf =
            ocl_alloc(g->ocl, CLIPCL_GEO_MLP * sizeof(float), "geo mlp buf");
    d_emb = ocl_upload(g->ocl, emb, CLIPCL_GEO_MLP * sizeof(float), "geo emb");
    /* Linear 768->768 + ReLU, then 768->512 (the result overwrites the
     * embedding buffer, which the first GEMM has already consumed). */
    ops_linear(g->ops, 1, CLIPCL_GEO_MLP, CLIPCL_GEO_MLP, d_emb, 0, g->mlp1w,
               g->mlp1b, g->img_buf, 0, CLIPCL_ACT_RELU, 0.0f, 0);
    ops_linear(g->ops, 1, CLIPCL_GEO_MLP, CLIPCL_GEO_DIM, g->img_buf, 0,
               g->mlp2w, g->mlp2b, d_emb, 0, CLIPCL_ACT_NONE, 0.0f, 0);
    ocl_read(g->ocl, d_emb, 0, out, CLIPCL_GEO_DIM * sizeof(float));
    ocl_release(g->ocl, &d_emb);
    return 0;
}

int clipcl_geoclip_locenc(struct clipcl_geoclip *g, const float *coords, int n,
                          float *out, char *err, size_t errsz)
{
    float *ee;
    cl_mem d_ee, d_feat;

    if (!g || !coords || !out || n < 1) {
        snprintf(err, errsz, "geoclip: null model, coords or out, or n < 1");
        return -1;
    }
    ee = G_malloc((size_t)n * 2 * sizeof(float));
    geo_equal_earth(coords, n, ee);
    d_ee = ocl_upload(g->ocl, ee, (size_t)n * 2 * sizeof(float), "geo coords");
    G_free(ee);
    d_feat = ocl_alloc(g->ocl, (size_t)n * CLIPCL_GEO_DIM * sizeof(float),
                       "geo feat");
    geo_capsules_dev(g, d_ee, n, d_feat);
    ocl_read(g->ocl, d_feat, 0, out,
             (size_t)n * CLIPCL_GEO_DIM * sizeof(float));
    ocl_release(g->ocl, &d_ee);
    ocl_release(g->ocl, &d_feat);
    return 0;
}

static int geo_cache_read(struct clipcl_geoclip *g, const char *path, int n,
                          cl_mem dst)
{
    size_t want = (size_t)n * CLIPCL_GEO_DIM * sizeof(float);
    FILE *f = fopen(path, "rb");
    long sz;
    float *h;

    if (!f)
        return 0;
    if (fseek(f, 0, SEEK_END) != 0 || (sz = ftell(f)) < 0 ||
        fseek(f, 0, SEEK_SET) != 0 || (size_t)sz != want) {
        fclose(f);
        return 0;
    }
    h = G_malloc(want);
    if (fread(h, 1, want, f) != want) {
        G_free(h);
        fclose(f);
        return 0;
    }
    fclose(f);
    ocl_write(g->ocl, dst, 0, h, want);
    G_free(h);
    return 1;
}

static int geo_cache_write(struct clipcl_geoclip *g, const char *path, int n,
                           cl_mem src)
{
    size_t want = (size_t)n * CLIPCL_GEO_DIM * sizeof(float);
    float *h = G_malloc(want);
    FILE *f;
    int ok;

    ocl_read(g->ocl, src, 0, h, want);
    f = fopen(path, "wb");
    ok = f && fwrite(h, 1, want, f) == want;
    if (f)
        fclose(f);
    G_free(h);
    return ok;
}

cl_mem clipcl_geoclip_gallery(struct clipcl_geoclip *g, const float *coords,
                              int n, const char *cache_path, char *err,
                              size_t errsz)
{
    float *ee;
    cl_mem d_ee, gallery;

    if (!g || !coords || n < 1) {
        snprintf(err, errsz, "geoclip: null model or coords, or n < 1");
        return NULL;
    }
    gallery = ocl_alloc(g->ocl, (size_t)n * CLIPCL_GEO_DIM * sizeof(float),
                        "geo gallery");
    if (cache_path && geo_cache_read(g, cache_path, n, gallery))
        return gallery;
    ee = G_malloc((size_t)n * 2 * sizeof(float));
    geo_equal_earth(coords, n, ee);
    d_ee = ocl_upload(g->ocl, ee, (size_t)n * 2 * sizeof(float), "geo coords");
    G_free(ee);
    geo_capsules_dev(g, d_ee, n, gallery);
    ocl_release(g->ocl, &d_ee);
    ops_l2norm_rows(g->ops, n, CLIPCL_GEO_DIM, gallery, gallery,
                    CLIPCL_GEO_EPS);
    /* A cache that cannot be written is not fatal: the features are
     * returned either way. */
    if (cache_path)
        geo_cache_write(g, cache_path, n, gallery);
    return gallery;
}

int clipcl_geoclip_cache_key(const char *locenc_path, const char *csv_path,
                             char out_hex[33], char *err, size_t errsz)
{
    clipcl_sha256 c;
    unsigned char dig[32];
    char h1[65], h2[65], full[65];

    if (!locenc_path || !csv_path) {
        snprintf(err, errsz, "geoclip: null path");
        return -1;
    }
    if (clipcl_sha256_file(locenc_path, h1, err, errsz))
        return -1;
    if (clipcl_sha256_file(csv_path, h2, err, errsz))
        return -1;
    clipcl_sha256_init(&c);
    clipcl_sha256_update(&c, h1, 64);
    clipcl_sha256_update(&c, h2, 64);
    clipcl_sha256_final(&c, dig);
    clipcl_sha256_hex(dig, full);
    memcpy(out_hex, full, 32);
    out_hex[32] = '\0';
    return 0;
}

/* The top-k invariants the topk kernel guarantees: every index lies in
 * 0..ng-1, no index appears twice, and the probabilities are in [0,1] and
 * non-increasing. PoCL (cpu profile) intermittently overwrites one of the
 * k output slots with deterministic float garbage — a magic pre-fill showed
 * the store is replaced, not lost — while the softmax probabilities in
 * d_logits, which topk reads, stay intact. The check is cheap (k <= 32) and
 * lets geolocate detect a corrupted read-back and recompute it. */
static int geo_topk_ok(const int *idxs, const float *probs, int ng, int k)
{
    int i, j;

    for (i = 0; i < k; i++) {
        if (idxs[i] < 0 || idxs[i] >= ng)
            return 0;
        /* The two-sided test also rejects NaN. */
        if (!(probs[i] >= 0.0f) || !(probs[i] <= 1.0f))
            return 0;
        for (j = 0; j < i; j++)
            if (idxs[j] == idxs[i])
                return 0;
        if (i > 0 && probs[i] > probs[i - 1])
            return 0;
    }
    return 1;
}

/* Host top-k of ng probabilities: the k largest, value descending and,
 * among equal values, the smaller index first — the order torch.topk and
 * the topk kernel produce, so a fallback result is indistinguishable from
 * a correct device one. O(ng*k) with k <= 32; only the corrupted path runs
 * it, and on the cpu profile d_logits already lives in host memory. */
static void geo_host_topk(const float *p, int ng, int k, int *idxs,
                          float *probs)
{
    char *used = G_calloc((size_t)ng, 1);
    int round, j;

    for (round = 0; round < k; round++) {
        int best = -1;
        float bv = -INFINITY;

        for (j = 0; j < ng; j++) {
            if (used[j])
                continue;
            if (p[j] > bv || (p[j] == bv && j < best)) {
                bv = p[j];
                best = j;
            }
        }
        if (best < 0) { /* k > ng: exhaust the gallery, as the kernel does */
            idxs[round] = 0x7fffffff;
            probs[round] = -INFINITY;
            continue;
        }
        used[best] = 1;
        idxs[round] = best;
        probs[round] = bv;
    }
    G_free(used);
}

int clipcl_geoclip_predict(struct clipcl_geoclip *g, const float *img_feat,
                           cl_mem gallery, int ng, int k, int *idxs,
                           float *probs, char *err, size_t errsz)
{
    cl_mem d_img, d_logits, d_vals, d_idxs;
    struct opnd A, B, C;

    if (!g || !img_feat || !gallery || !idxs || !probs) {
        snprintf(err, errsz, "geoclip: null argument");
        return -1;
    }
    if (ng < 1 || k < 1 || k > 32) {
        snprintf(err, errsz, "geoclip: ng %d or k %d out of range", ng, k);
        return -1;
    }
    d_img =
        ocl_upload(g->ocl, img_feat, CLIPCL_GEO_DIM * sizeof(float), "geo img");
    ops_l2norm_rows(g->ops, 1, CLIPCL_GEO_DIM, d_img, d_img, CLIPCL_GEO_EPS);
    if (g->logits_cap < ng) {
        ocl_release(g->ocl, &g->logits);
        g->logits = ocl_alloc(g->ocl, (size_t)ng * sizeof(float), "geo logits");
        g->logits_cap = ng;
    }
    d_logits = g->logits;
    /* logits = exp(logit_scale) * (img_n @ gallery^T): one row, the
     * scale is the GEMM alpha. */
    A = ops_mat(d_img, 0, CLIPCL_GEO_DIM);
    B = ops_mat(gallery, 0, CLIPCL_GEO_DIM);
    C = ops_mat(d_logits, 0, ng);
    ops_gemm(g->ops, 1, ng, CLIPCL_GEO_DIM, A, B, 1, C, 1, 1, NULL, 0, NULL, 0,
             expf(g->logit_scale), CLIPCL_ACT_NONE, 0.0f);
    ops_softmax_rows(g->ops, d_logits, 1, ng, 1.0f);
    d_vals = ocl_alloc(g->ocl, (size_t)k * sizeof(float), "geo topv");
    d_idxs = ocl_alloc(g->ocl, (size_t)k * sizeof(cl_int), "geo topi");
    ops_topk(g->ops, d_logits, ng, d_vals, d_idxs, ng, k, 1);
    ocl_read(g->ocl, d_vals, 0, probs, (size_t)k * sizeof(float));
    ocl_read(g->ocl, d_idxs, 0, idxs, (size_t)k * sizeof(cl_int));
    /* PoCL (cpu profile) intermittently overwrites one topk output slot
     * with deterministic float garbage; a magic pre-fill proved the store
     * is replaced, not lost, and that d_logits — the softmax probabilities
     * topk reads — is untouched. Validate the device result and, on any
     * broken invariant, recompute the top-k on the host from d_logits. The
     * gpu path validates clean and keeps the 20-byte read-back; the
     * fallback only ever runs on the corrupted cpu path. */
    if (!geo_topk_ok(idxs, probs, ng, k)) {
        float *lg = G_malloc((size_t)ng * sizeof(float));

        ocl_read(g->ocl, d_logits, 0, lg, (size_t)ng * sizeof(float));
        geo_host_topk(lg, ng, k, idxs, probs);
        G_free(lg);
        if (getenv("CLIPCL_TOPK_DEBUG"))
            fprintf(stderr,
                    "clipcl: geoclip device top-k invalid (ng=%d k=%d),"
                    " host fallback used\n",
                    ng, k);
    }
    ocl_release(g->ocl, &d_img);
    ocl_release(g->ocl, &d_vals);
    ocl_release(g->ocl, &d_idxs);
    return 0;
}