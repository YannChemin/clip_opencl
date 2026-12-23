/* SPDX-License-Identifier: Unlicense
 * test_kernels.c — P2: every OpenCL kernel of kernels.cl against a
 * double-precision host reference, at the real CLIP/GeoCLIP shapes:
 * QKV-like products (257 x 768 x 768), MLP products (257 x 1024 x 1024,
 * 257 x 768 x 3072), patch-embed convs (224 px -> 256 patches and
 * 336 px -> 576), vision attention (257 and 577 tokens, 16 heads of
 * 64), causal text attention (77 tokens, 12 heads), LayerNorm (768 and
 * 1024), softmax over a 100k gallery, RFF, top-k (with planted ties),
 * L2-norm, transpose, axpby and act_map — on the auto-selected device,
 * on a forced-CPU profile (gemm_cpu_t / gemm_cpu_n / attention_cpu) and
 * with half-precision weights (precision=fp16, operand B read as half).
 *
 * Tolerances: TODO §6 asks max abs error <= 1e-5 x max for kernels;
 * for outputs bounded by 1 (softmax, attention, layernorm, l2norm) the
 * fp32 device cannot always reach 1e-5 of a small max, so those carry a
 * 1e-6 absolute floor instead. top-k values and indices are compared
 * exactly (they are copies and selections, no arithmetic).
 *
 * The P0 golden dumps are post-tower outputs (vision blocks, embeddings,
 * location features); no single P2 kernel has a golden of its own, so
 * the block-by-block golden checks start in P4.
 *
 * Skips (exit 77) when no OpenCL device builds the kernels.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <math.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compat.h"
#include "ocl_backend.h"
#include "ops.h"
#include "pth_loader.h" /* pth_f32_to_f16 */

#include "test_util.h"

/* ---------------- deterministic RNG (splitmix64) ---------------- */

static uint64_t rng_s;

static void rng_seed(uint64_t s) { rng_s = s ? s : 0x9e3779b97f4a7c15ULL; }

static uint64_t rng_next(void)
{
    uint64_t z = (rng_s += 0x9e3779b97f4a7c15ULL);

    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double rnd01(void)
{
    return (double)(rng_next() >> 11) * (1.0 / 9007199254740992.0);
}

static float rndf(void) /* uniform [-1, 1) */
{
    return (float)(2.0 * rnd01() - 1.0);
}

/* IEEE binary16 decode, for the fp16-weight reference. */
static float h2f(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ff, u;
    float f;

    if (exp == 0) {
        if (man == 0)
            u = sign;
        else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400)) {
                man <<= 1;
                exp--;
            }
            u = sign | (exp << 23) | ((man & 0x3ff) << 13);
        }
    }
    else if (exp == 31)
        u = sign | 0x7f800000 | (man << 13);
    else
        u = sign | ((exp + 127 - 15) << 23) | (man << 13);
    memcpy(&f, &u, 4);
    return f;
}

static float f16q(float v) { return h2f(pth_f32_to_f16(v)); }

/* ---------------- comparison ---------------- */

/* TODO §6: max abs error <= 1e-5 x max |ref|; floor for outputs bounded
 * by 1 where fp32 cannot always reach 1e-5 of a small max. */
static int cmp_buf(const double *got, const double *ref, size_t n,
                   double floor_abs, const char *what)
{
    double maxref = 0, worst = 0;
    size_t wi = 0, i;

    for (i = 0; i < n; i++) {
        double e = fabs(got[i] - ref[i]);

        if (e > worst) {
            worst = e;
            wi = i;
        }
        if (fabs(ref[i]) > maxref)
            maxref = fabs(ref[i]);
    }
    {
        double tol = 1e-5 * maxref + floor_abs;
        int ok = worst <= tol;

        CHECK_MSG(ok,
                  "%s: max abs err %.3g at %zu > tol %.3g "
                  "(max|ref| %.3g, floor %g)",
                  what, worst, wi, tol, maxref, floor_abs);
        return ok;
    }
}

/* ---------------- double-precision references ---------------- */

static double ref_act(double v, int act, float slope)
{
    switch (act) {
    case CLIPCL_ACT_GELU:
        return 0.5 * v * (1.0 + erf(v * 0.70710678118654752));
    case CLIPCL_ACT_RELU:
        return fmax(v, 0.0);
    case CLIPCL_ACT_LEAKY:
        return v >= 0 ? v : (double)slope * v;
    case CLIPCL_ACT_GELU_TANH:
        return 0.5 * v *
               (1.0 + tanh(0.79788456080286536 * (v + 0.044715 * v * v * v)));
    case CLIPCL_ACT_QGELU:
        return v * (1.0 / (1.0 + exp(-1.702 * v)));
    }
    return v;
}

/* GEMM as the tests call it: A (M, K), B (N, K) with transb or
 * (K, N) without, bias by column, alpha 1, no batching. */
static void ref_gemm(int M, int N, int K, const float *A, const float *B,
                     int transb, const float *bias, int act, float slope,
                     const float *R, double *C)
{
    int m, n, k;

    for (m = 0; m < M; m++)
        for (n = 0; n < N; n++) {
            double acc = 0.0, v;

            for (k = 0; k < K; k++) {
                double a = A[(long)m * K + k];
                double b = transb ? B[(long)n * K + k] : B[(long)k * N + n];

                acc += a * b;
            }
            v = acc;
            if (bias)
                v += bias[n];
            v = ref_act(v, act, slope);
            if (R)
                v += R[(long)m * N + n];
            C[(long)m * N + n] = v;
        }
}

static void ref_layernorm(long rows, int C, const float *X, const float *g,
                          const float *b, float eps, double *Y)
{
    long r;
    int c;

    for (r = 0; r < rows; r++) {
        const float *x = X + r * C;
        double s = 0, mean, var = 0, sc;

        for (c = 0; c < C; c++)
            s += x[c];
        mean = s / C;
        for (c = 0; c < C; c++) {
            double d = x[c] - mean;

            var += d * d;
        }
        var /= C;
        sc = 1.0 / sqrt(var + eps);
        for (c = 0; c < C; c++) {
            double v = (x[c] - mean) * sc;

            if (g)
                v = v * g[c] + b[c];
            Y[r * C + c] = v;
        }
    }
}

static void ref_softmax(long rows, int L, const float *S, float scale,
                        double *Y)
{
    long r;
    int j;

    for (r = 0; r < rows; r++) {
        const float *s = S + r * L;
        double m = -INFINITY, sum = 0;

        for (j = 0; j < L; j++)
            m = fmax(m, s[j] * scale);
        for (j = 0; j < L; j++)
            sum += exp(s[j] * scale - m);
        for (j = 0; j < L; j++)
            Y[r * L + j] = exp(s[j] * scale - m) / sum;
    }
}

/* Attention with the ops_attention layout contract: Q/K/V are operand
 * offsets into host arrays of the same buffers, head h at columns
 * h * d .. h * d + d - 1. */
static void ref_attention(const float *qkv, long qoff, int ldq,
                          const float *qkvb, long koff, int ldk,
                          const float *qkvv, long voff, int ldv, long ooff,
                          int ldo, int Nq, int Nk, int nh, int d, float scale,
                          int causal, double *o)
{
    int h, i, j, c;

    for (h = 0; h < nh; h++)
        for (i = 0; i < Nq; i++) {
            double sc[1024], m = -INFINITY, sum = 0;

            for (j = 0; j < Nk; j++) {
                double s = 0;

                if (causal && j > i) {
                    sc[j] = -INFINITY;
                    continue;
                }
                for (c = 0; c < d; c++)
                    s += (double)qkv[qoff + (long)i * ldq + h * d + c] *
                         (double)qkvb[koff + (long)j * ldk + h * d + c];
                sc[j] = s * scale;
            }
            for (j = 0; j < Nk; j++)
                m = fmax(m, sc[j]);
            for (j = 0; j < Nk; j++)
                sum += exp(sc[j] - m);
            for (c = 0; c < d; c++) {
                double acc = 0;

                for (j = 0; j < Nk; j++)
                    acc += exp(sc[j] - m) *
                           (double)qkvv[voff + (long)j * ldv + h * d + c];
                o[ooff + (long)i * ldo + h * d + c] = acc / sum;
            }
        }
}

/* CLIP's patch-embed conv, directly: out (K, Ho * Wo), wt (K, C, k, k). */
static void ref_patch_embed(int K, int C, int H, int W, int k, int s,
                            const float *img, const float *wt, double *out)
{
    int Ho = (H - k) / s + 1, Wo = (W - k) / s + 1;
    int o, oy, ox, c, i, j;

    for (o = 0; o < K; o++)
        for (oy = 0; oy < Ho; oy++)
            for (ox = 0; ox < Wo; ox++) {
                double acc = 0;
                const float *w = wt + (size_t)o * C * k * k;

                for (c = 0; c < C; c++)
                    for (i = 0; i < k; i++)
                        for (j = 0; j < k; j++)
                            acc +=
                                (double)img[((size_t)c * H + oy * s + i) * W +
                                            ox * s + j] *
                                w[(size_t)c * k * k + i * k + j];
                out[(size_t)o * Ho * Wo + oy * Wo + ox] = acc;
            }
}

static void ref_rff(int n, int E, const float *V, const float *B, double *Out)
{
    const double TWO_PI = 6.283185307179586;
    int r, j;

    for (r = 0; r < n; r++)
        for (j = 0; j < E; j++) {
            double a = TWO_PI * ((double)V[2 * r] * B[2 * j] +
                                 (double)V[2 * r + 1] * B[2 * j + 1]);

            Out[(size_t)r * 2 * E + j] = cos(a);
            Out[(size_t)r * 2 * E + E + j] = sin(a);
        }
}

struct kv {
    float v;
    int i;
};

static int kv_cmp(const void *a, const void *b)
{
    const struct kv *x = a, *y = b;

    if (x->v != y->v)
        return x->v > y->v ? -1 : 1;
    return x->i < y->i ? -1 : 1;
}

/* torch.topk order: descending, equal values in ascending index. */
static void ref_topk(int n, int k, const float *S, float *Vals, int *Idxs)
{
    struct kv *all = G_malloc((size_t)n * sizeof(*all));
    int t;

    for (t = 0; t < n; t++) {
        all[t].v = S[t];
        all[t].i = t;
    }
    qsort(all, (size_t)n, sizeof(*all), kv_cmp);
    for (t = 0; t < k; t++) {
        Vals[t] = all[t].v;
        Idxs[t] = all[t].i;
    }
    G_free(all);
}

static void ref_l2norm(long rows, int C, const float *X, float eps, double *Y)
{
    long r;
    int c;

    for (r = 0; r < rows; r++) {
        double s = 0, inv;

        for (c = 0; c < C; c++)
            s += (double)X[r * C + c] * X[r * C + c];
        inv = 1.0 / fmax(sqrt(s), eps);
        for (c = 0; c < C; c++)
            Y[r * C + c] = X[r * C + c] * inv;
    }
}

/* ---------------- GEMM cases ---------------- */

/* One full GEMM with epilogues against the double reference. halfb
 * uploads B through ocl_upload_weight (precision=fp16 backends only)
 * and quantises the reference the same way. */
static void gemm_case(struct ops *o, const char *what, int M, int N, int K,
                      int transb, int use_bias, int act, int use_res,
                      int inplace, int halfb)
{
    float *A = G_malloc((size_t)M * K * sizeof(float));
    float *Bf = G_malloc((size_t)N * K * sizeof(float));
    float *bias = use_bias ? G_malloc((size_t)N * sizeof(float)) : NULL;
    float *R = use_res ? G_malloc((size_t)M * N * sizeof(float)) : NULL;
    float *got = G_malloc((size_t)M * N * sizeof(float));
    double *ref = G_malloc((size_t)M * N * sizeof(double));
    float *Bq = halfb ? G_malloc((size_t)N * K * sizeof(float)) : NULL;
    cl_mem dA, dB, dC, dR = 0, db = 0;
    size_t i;

    for (i = 0; i < (size_t)M * K; i++)
        A[i] = rndf();
    for (i = 0; i < (size_t)N * K; i++)
        Bf[i] = rndf();
    if (bias)
        for (i = 0; i < (size_t)N; i++)
            bias[i] = rndf();
    if (R)
        for (i = 0; i < (size_t)M * N; i++)
            R[i] = rndf();
    if (halfb) {
        CHECK(o->ocl->fp16w);
        for (i = 0; i < (size_t)N * K; i++)
            Bq[i] = f16q(Bf[i]);
    }

    dA = ocl_upload(o->ocl, A, (size_t)M * K * sizeof(float), what);
    dB = halfb ? ocl_upload_weight(o->ocl, Bf, (size_t)N * K, what)
               : ocl_upload(o->ocl, Bf, (size_t)N * K * sizeof(float), what);
    /* inplace: the residual buffer IS the output buffer, the aliasing
     * the kernel contract allows (C = act(A B + bias) + C in place). */
    dC = ocl_alloc(o->ocl, (size_t)M * N * sizeof(float), what);
    if (R && inplace)
        ocl_write(o->ocl, dC, 0, R, (size_t)M * N * sizeof(float));
    if (bias)
        db = ocl_upload(o->ocl, bias, (size_t)N * sizeof(float), what);
    if (R && !inplace)
        dR = ocl_upload(o->ocl, R, (size_t)M * N * sizeof(float), what);

    ops_gemm(o, M, N, K, ops_mat(dA, 0, K), ops_mat(dB, 0, transb ? K : N),
             transb, ops_mat(dC, 0, N), 1, 1, db, 0,
             R ? (inplace ? dC : dR) : 0, 0, 1.0f, act,
             use_bias || act ? 0.1f : 0.0f);
    ocl_read(o->ocl, dC, 0, got, (size_t)M * N * sizeof(float));

    ref_gemm(M, N, K, A, halfb ? Bq : Bf, transb, bias, act,
             act == CLIPCL_ACT_LEAKY ? 0.1f : 0.0f, R, ref);
    {
        double *gd = G_malloc((size_t)M * N * sizeof(double));

        for (i = 0; i < (size_t)M * N; i++)
            gd[i] = got[i];
        cmp_buf(gd, ref, (size_t)M * N, 0.0, what);
        G_free(gd);
    }
    G_free(A);
    G_free(Bf);
    G_free(Bq);
    G_free(bias);
    G_free(R);
    G_free(got);
    G_free(ref);
    ocl_release(o->ocl, &dA);
    ocl_release(o->ocl, &dB);
    ocl_release(o->ocl, &dC);
    if (dR)
        ocl_release(o->ocl, &dR);
    if (db)
        ocl_release(o->ocl, &db);
}

/* ---------------- attention ---------------- */

/* Nq == Nk == N tokens in one QKV buffer (N, 3 * nh * d), out (N, nh * d). */
static void attn_case(struct ops *o, const char *what, int N, int nh, int d,
                      int causal)
{
    long qkv_n = (long)N * 3 * nh * d, o_n = (long)N * nh * d;
    float *qkv = G_malloc((size_t)qkv_n * sizeof(float));
    float *got = G_malloc((size_t)o_n * sizeof(float));
    double *ref = G_malloc((size_t)o_n * sizeof(double));
    cl_mem dqkv, do_;
    size_t i;
    float scale = 1.0f / sqrtf((float)d);

    for (i = 0; i < (size_t)qkv_n; i++)
        qkv[i] = rndf();
    dqkv = ocl_upload(o->ocl, qkv, (size_t)qkv_n * sizeof(float), what);
    do_ = ocl_alloc(o->ocl, (size_t)o_n * sizeof(float), what);

    ops_attention(o, ops_mat(dqkv, 0, 3 * nh * d),
                  ops_mat(dqkv, nh * d, 3 * nh * d),
                  ops_mat(dqkv, 2 * nh * d, 3 * nh * d),
                  ops_mat(do_, 0, nh * d), N, N, nh, d, scale, NULL, causal);
    ocl_read(o->ocl, do_, 0, got, (size_t)o_n * sizeof(float));

    ref_attention(qkv, 0, 3 * nh * d, qkv, nh * d, 3 * nh * d, qkv, 2 * nh * d,
                  3 * nh * d, 0, nh * d, N, N, nh, d, scale, causal, ref);
    {
        double *gd = G_malloc((size_t)o_n * sizeof(double));

        for (i = 0; i < (size_t)o_n; i++)
            gd[i] = got[i];
        cmp_buf(gd, ref, (size_t)o_n, 1e-6, what);
        G_free(gd);
    }
    G_free(qkv);
    G_free(got);
    G_free(ref);
    ocl_release(o->ocl, &dqkv);
    ocl_release(o->ocl, &do_);
}

/* ---------------- patch embed ---------------- */

static void patch_case(struct ops *o, int S)
{
    size_t img_n = (size_t)3 * S * S, wt_n = (size_t)1024 * 3 * 14 * 14;
    int L = (S / 14) * (S / 14);
    float *img = G_malloc(img_n * sizeof(float));
    float *wt = G_malloc(wt_n * sizeof(float));
    float *got = G_malloc((size_t)1024 * L * sizeof(float));
    double *ref = G_malloc((size_t)1024 * L * sizeof(double));
    cl_mem dimg, dwt, dout;
    size_t i;

    for (i = 0; i < img_n; i++)
        img[i] = rndf();
    for (i = 0; i < wt_n; i++)
        wt[i] = rndf();
    dimg = ocl_upload(o->ocl, img, img_n * sizeof(float), "patch-img");
    dwt = ocl_upload(o->ocl, wt, wt_n * sizeof(float), "patch-wt");
    dout = ocl_alloc(o->ocl, (size_t)1024 * L * sizeof(float), "patch-out");

    ops_patch_embed(o, dimg, 3, S, S, dwt, 1024, 14, 14, dout);
    ocl_read(o->ocl, dout, 0, got, (size_t)1024 * L * sizeof(float));

    ref_patch_embed(1024, 3, S, S, 14, 14, img, wt, ref);
    {
        double *gd = G_malloc((size_t)1024 * L * sizeof(double));

        for (i = 0; i < (size_t)1024 * L; i++)
            gd[i] = got[i];
        cmp_buf(gd, ref, (size_t)1024 * L, 0.0, "patch-embed");
        G_free(gd);
    }
    printf("patch-embed %d px: %d patches, %zu outputs\n", S, L,
           (size_t)1024 * L);
    G_free(img);
    G_free(wt);
    G_free(got);
    G_free(ref);
    ocl_release(o->ocl, &dimg);
    ocl_release(o->ocl, &dwt);
    ocl_release(o->ocl, &dout);
}

/* ---------------- main suite ---------------- */

static void test_gemm_all(struct ops *o)
{
    /* QKV-like: tokens x width, weight [out, in] (transb), no epilogue. */
    gemm_case(o, "gemm_qkv", 257, 768, 768, 1, 0, CLIPCL_ACT_NONE, 0, 0, 0);
    /* MLP up with quick_gelu and bias; MLP down with an in-place
     * residual (the R buffer IS the C buffer, gemm_big aliasing). */
    gemm_case(o, "gemm_mlp_up", 257, 4096, 1024, 1, 1, CLIPCL_ACT_QGELU, 0, 0,
              0);
    gemm_case(o, "gemm_mlp_dn_res", 257, 1024, 4096, 1, 1, CLIPCL_ACT_NONE, 1,
              1, 0);
    /* transb == 0 (B stored K x N), bias by column, relu. */
    gemm_case(o, "gemm_notransb", 300, 200, 96, 0, 1, CLIPCL_ACT_RELU, 0, 0, 0);
    /* Small misaligned product: generic kernel, bounds paths. */
    gemm_case(o, "gemm_small", 100, 65, 33, 1, 0, CLIPCL_ACT_NONE, 0, 0, 0);
    /* quick_gelu alone, at the edges of the sigmoid. */
    gemm_case(o, "gemm_qgelu_edges", 130, 128, 64, 1, 0, CLIPCL_ACT_QGELU, 0, 0,
              0);
}

static void test_row_kernels(struct ops *o)
{
    /* LayerNorm: vision width with affine, in place; text width plain. */
    {
        long rows = 257;
        int C = 768;
        float *X = G_malloc((size_t)rows * C * sizeof(float));
        float *g = G_malloc((size_t)C * sizeof(float));
        float *b = G_malloc((size_t)C * sizeof(float));
        float *got = G_malloc((size_t)rows * C * sizeof(float));
        double *ref = G_malloc((size_t)rows * C * sizeof(double));
        cl_mem dX, dg, db;
        size_t i;

        for (i = 0; i < (size_t)rows * C; i++)
            X[i] = rndf() * 3.0f + 1.0f;
        for (i = 0; i < (size_t)C; i++) {
            g[i] = 0.5f + rndf() * 0.5f;
            b[i] = rndf() * 0.1f;
        }
        dX = ocl_upload(o->ocl, X, (size_t)rows * C * sizeof(float), "lnX");
        dg = ocl_upload(o->ocl, g, (size_t)C * sizeof(float), "lng");
        db = ocl_upload(o->ocl, b, (size_t)C * sizeof(float), "lnb");
        /* In place: Y == X. */
        ops_layernorm(o, rows, C, dX, dX, dg, db, 1e-5f, CLIPCL_ACT_NONE, 0.0f);
        ocl_read(o->ocl, dX, 0, got, (size_t)rows * C * sizeof(float));
        ref_layernorm(rows, C, X, g, b, 1e-5f, ref);
        {
            double *gd = G_malloc((size_t)rows * C * sizeof(double));

            for (i = 0; i < (size_t)rows * C; i++)
                gd[i] = got[i];
            cmp_buf(gd, ref, (size_t)rows * C, 1e-6, "layernorm 257x768");
            G_free(gd);
        }
        G_free(X);
        G_free(g);
        G_free(b);
        G_free(got);
        G_free(ref);
        ocl_release(o->ocl, &dX);
        ocl_release(o->ocl, &dg);
        ocl_release(o->ocl, &db);
    }
    {
        long rows = 577;
        int C = 1024;
        float *X = G_malloc((size_t)rows * C * sizeof(float));
        float *got = G_malloc((size_t)rows * C * sizeof(float));
        double *ref = G_malloc((size_t)rows * C * sizeof(double));
        cl_mem dX;
        size_t i;

        for (i = 0; i < (size_t)rows * C; i++)
            X[i] = rndf();
        dX = ocl_upload(o->ocl, X, (size_t)rows * C * sizeof(float), "lnX2");
        ops_layernorm(o, rows, C, dX, dX, NULL, NULL, 1e-5f, CLIPCL_ACT_NONE,
                      0.0f);
        ocl_read(o->ocl, dX, 0, got, (size_t)rows * C * sizeof(float));
        ref_layernorm(rows, C, X, NULL, NULL, 1e-5f, ref);
        {
            double *gd = G_malloc((size_t)rows * C * sizeof(double));

            for (i = 0; i < (size_t)rows * C; i++)
                gd[i] = got[i];
            cmp_buf(gd, ref, (size_t)rows * C, 1e-6, "layernorm 577x1024");
            G_free(gd);
        }
        G_free(X);
        G_free(got);
        G_free(ref);
        ocl_release(o->ocl, &dX);
    }

    /* Softmax: short rows and the 100k gallery. */
    {
        long rows = 3;
        int L = 77;
        float *S = G_malloc((size_t)rows * L * sizeof(float));
        float *got = G_malloc((size_t)rows * L * sizeof(float));
        double *ref = G_malloc((size_t)rows * L * sizeof(double));
        cl_mem dS;
        size_t i;

        for (i = 0; i < (size_t)rows * L; i++)
            S[i] = rndf() * 4.0f;
        dS = ocl_upload(o->ocl, S, (size_t)rows * L * sizeof(float), "smS");
        ops_softmax_rows(o, dS, rows, L, 1.0f);
        ocl_read(o->ocl, dS, 0, got, (size_t)rows * L * sizeof(float));
        ref_softmax(rows, L, S, 1.0f, ref);
        {
            double *gd = G_malloc((size_t)rows * L * sizeof(double));

            for (i = 0; i < (size_t)rows * L; i++)
                gd[i] = got[i];
            cmp_buf(gd, ref, (size_t)rows * L, 1e-6, "softmax 3x77");
            G_free(gd);
        }
        G_free(S);
        G_free(got);
        G_free(ref);
        ocl_release(o->ocl, &dS);
    }
    {
        long rows = 1;
        int L = 100000;
        float *S = G_malloc((size_t)L * sizeof(float));
        float *got = G_malloc((size_t)L * sizeof(float));
        double *ref = G_malloc((size_t)L * sizeof(double));
        cl_mem dS;
        size_t i;

        for (i = 0; i < (size_t)L; i++)
            S[i] = rndf() * 6.0f;
        dS = ocl_upload(o->ocl, S, (size_t)L * sizeof(float), "smS100k");
        ops_softmax_rows(o, dS, rows, L, 0.5f);
        ocl_read(o->ocl, dS, 0, got, (size_t)L * sizeof(float));
        ref_softmax(rows, L, S, 0.5f, ref);
        {
            double *gd = G_malloc((size_t)L * sizeof(double));

            for (i = 0; i < (size_t)L; i++)
                gd[i] = got[i];
            cmp_buf(gd, ref, (size_t)L, 1e-6, "softmax 1x100000");
            G_free(gd);
        }
        G_free(S);
        G_free(got);
        G_free(ref);
        ocl_release(o->ocl, &dS);
    }

    /* L2-norm: the gallery shape plus one all-zero row (the eps path). */
    {
        long rows = 1000;
        int C = 512;
        float *X = G_malloc((size_t)rows * C * sizeof(float));
        float *got = G_malloc((size_t)rows * C * sizeof(float));
        double *ref = G_malloc((size_t)rows * C * sizeof(double));
        cl_mem dX;
        size_t i;

        for (i = 0; i < (size_t)rows * C; i++)
            X[i] = rndf();
        for (i = 0; i < (size_t)C; i++)
            X[3 * (size_t)C + i] = 0.0f;
        dX = ocl_upload(o->ocl, X, (size_t)rows * C * sizeof(float), "l2X");
        ops_l2norm_rows(o, rows, C, dX, dX, 1e-12f);
        ocl_read(o->ocl, dX, 0, got, (size_t)rows * C * sizeof(float));
        ref_l2norm(rows, C, X, 1e-12f, ref);
        {
            double *gd = G_malloc((size_t)rows * C * sizeof(double));

            for (i = 0; i < (size_t)rows * C; i++)
                gd[i] = got[i];
            cmp_buf(gd, ref, (size_t)rows * C, 1e-6, "l2norm 1000x512");
            G_free(gd);
        }
        G_free(X);
        G_free(got);
        G_free(ref);
        ocl_release(o->ocl, &dX);
    }
}

static void test_attention_all(struct ops *o)
{
    /* Vision: 257 tokens, 16 heads of 64 (224 px) and 577 (336 px). */
    attn_case(o, "attn_vision_257", 257, 16, 64, 0);
    attn_case(o, "attn_vision_577", 577, 16, 64, 0);
    /* Text: causal, 77 tokens, 12 heads of 64. */
    attn_case(o, "attn_text_causal_77", 77, 12, 64, 1);
}

static void test_geo_kernels(struct ops *o)
{
    /* RFF at well-conditioned frequencies. The real capsules use
     * sigma up to 256, where 2 pi v.b reaches ~1e5 radians: fp32 cannot
     * represent the argument to better than ~0.01 rad there, so cos/sin
     * are inherently implementation-sensitive at that scale (a P6
     * concern for matching the golden, not a kernel error). */
    {
        int n = 1000, E = 256;
        float *V = G_malloc((size_t)n * 2 * sizeof(float));
        float *B = G_malloc((size_t)E * 2 * sizeof(float));
        float *got = G_malloc((size_t)n * 2 * E * sizeof(float));
        double *ref = G_malloc((size_t)n * 2 * E * sizeof(double));
        cl_mem dV, dB, dO;
        size_t i;

        for (i = 0; i < (size_t)n * 2; i++)
            V[i] = rndf() * 1.5f;
        for (i = 0; i < (size_t)E * 2; i++)
            B[i] = rndf();
        dV = ocl_upload(o->ocl, V, (size_t)n * 2 * sizeof(float), "rffV");
        dB = ocl_upload(o->ocl, B, (size_t)E * 2 * sizeof(float), "rffB");
        dO = ocl_alloc(o->ocl, (size_t)n * 2 * E * sizeof(float), "rffO");
        ops_rff(o, dV, dB, dO, n, E);
        ocl_read(o->ocl, dO, 0, got, (size_t)n * 2 * E * sizeof(float));
        ref_rff(n, E, V, B, ref);
        {
            double *gd = G_malloc((size_t)n * 2 * E * sizeof(double));

            for (i = 0; i < (size_t)n * 2 * E; i++)
                gd[i] = got[i];
            cmp_buf(gd, ref, (size_t)n * 2 * E, 1e-6, "rff 1000x256");
            G_free(gd);
        }
        G_free(V);
        G_free(B);
        G_free(got);
        G_free(ref);
        ocl_release(o->ocl, &dV);
        ocl_release(o->ocl, &dB);
        ocl_release(o->ocl, &dO);
    }

    /* top-k: gallery-sized random row, and small rows with planted
     * ties straddling work-items (equal values, ascending indices). */
    {
        int n = 100000, k = 5, rows = 1;
        float *S = G_malloc((size_t)n * sizeof(float));
        float *gv = G_malloc((size_t)k * sizeof(float));
        int *gi = G_malloc((size_t)k * sizeof(int));
        float *rv = G_malloc((size_t)k * sizeof(float));
        int *ri = G_malloc((size_t)k * sizeof(int));
        cl_mem dS, dV, dI;
        size_t i;
        int t, bad;

        for (i = 0; i < (size_t)n; i++)
            S[i] = rndf();
        dS = ocl_upload(o->ocl, S, (size_t)n * sizeof(float), "topkS");
        dV = ocl_alloc(o->ocl, (size_t)k * sizeof(float), "topkV");
        dI = ocl_alloc(o->ocl, (size_t)k * sizeof(int), "topkI");
        ops_topk(o, dS, n, dV, dI, n, k, rows);
        ocl_read(o->ocl, dV, 0, gv, (size_t)k * sizeof(float));
        ocl_read(o->ocl, dI, 0, gi, (size_t)k * sizeof(int));
        ref_topk(n, k, S, rv, ri);
        bad = 0;
        for (t = 0; t < k; t++)
            if (gv[t] != rv[t] || gi[t] != ri[t])
                bad++;
        CHECK_MSG(bad == 0, "topk 1x100000 k=5: %d/%d mismatched", bad, k);
        printf("topk 1x100000 k=5: best %.4f at %d\n", gv[0], gi[0]);
        G_free(S);
        G_free(gv);
        G_free(gi);
        G_free(rv);
        G_free(ri);
        ocl_release(o->ocl, &dS);
        ocl_release(o->ocl, &dV);
        ocl_release(o->ocl, &dI);
    }
    {
        int n = 500, k = 7, rows = 3;
        float *S = G_malloc((size_t)n * rows * sizeof(float));
        float *gv = G_malloc((size_t)k * rows * sizeof(float));
        int *gi = G_malloc((size_t)k * rows * sizeof(int));
        float *rv = G_malloc((size_t)k * sizeof(float));
        int *ri = G_malloc((size_t)k * sizeof(int));
        cl_mem dS, dV, dI;
        size_t i;
        int r, t, bad;

        for (i = 0; i < (size_t)n * rows; i++)
            S[i] = rndf();
        /* Plant a run of identical maxima in each row, split across the
         * 256-item work-group boundaries. */
        for (r = 0; r < rows; r++)
            for (t = n / 2; t < n / 2 + 40; t++)
                S[(size_t)r * n + t] = 5.0f;
        dS = ocl_upload(o->ocl, S, (size_t)n * rows * sizeof(float), "topkS2");
        dV = ocl_alloc(o->ocl, (size_t)k * rows * sizeof(float), "topkV2");
        dI = ocl_alloc(o->ocl, (size_t)k * rows * sizeof(int), "topkI2");
        ops_topk(o, dS, n, dV, dI, n, k, rows);
        ocl_read(o->ocl, dV, 0, gv, (size_t)k * rows * sizeof(float));
        ocl_read(o->ocl, dI, 0, gi, (size_t)k * rows * sizeof(int));
        bad = 0;
        for (r = 0; r < rows; r++) {
            ref_topk(n, k, S + (size_t)r * n, rv, ri);
            for (t = 0; t < k; t++)
                if (gv[(size_t)r * k + t] != rv[t] ||
                    gi[(size_t)r * k + t] != ri[t])
                    bad++;
        }
        CHECK_MSG(bad == 0, "topk 3x500 k=7 with ties: %d/%d mismatched", bad,
                  k * rows);
        G_free(S);
        G_free(gv);
        G_free(gi);
        G_free(rv);
        G_free(ri);
        ocl_release(o->ocl, &dS);
        ocl_release(o->ocl, &dV);
        ocl_release(o->ocl, &dI);
    }
}

static void test_misc(struct ops *o)
{
    /* transpose2d: channel-major (C, HW) to token-major (HW, C). */
    {
        int R = 257, C = 1024;
        float *in = G_malloc((size_t)R * C * sizeof(float));
        float *got = G_malloc((size_t)R * C * sizeof(float));
        cl_mem din, dout;
        size_t i;
        int r, c, bad = 0;

        for (i = 0; i < (size_t)R * C; i++)
            in[i] = rndf();
        din = ocl_upload(o->ocl, in, (size_t)R * C * sizeof(float), "trIn");
        dout = ocl_alloc(o->ocl, (size_t)R * C * sizeof(float), "trOut");
        ops_transpose2d(o, din, dout, R, C, 1, 0);
        ocl_read(o->ocl, dout, 0, got, (size_t)R * C * sizeof(float));
        for (r = 0; r < R; r++)
            for (c = 0; c < C; c++)
                if (got[(size_t)c * R + r] != in[(size_t)r * C + c])
                    bad++;
        CHECK_MSG(bad == 0, "transpose2d %dx%d: %d wrong", R, C, bad);
        G_free(in);
        G_free(got);
        ocl_release(o->ocl, &din);
        ocl_release(o->ocl, &dout);
    }

    /* axpby with a broadcast b (the position-embedding add shape). */
    {
        long n = 10000;
        int bmod = 257;
        float *a = G_malloc((size_t)n * sizeof(float));
        float *b = G_malloc((size_t)bmod * sizeof(float));
        float *got = G_malloc((size_t)n * sizeof(float));
        double *ref = G_malloc((size_t)n * sizeof(double));
        cl_mem da, db, dout;
        size_t i;

        for (i = 0; i < (size_t)n; i++)
            a[i] = rndf();
        for (i = 0; i < (size_t)bmod; i++)
            b[i] = rndf();
        da = ocl_upload(o->ocl, a, (size_t)n * sizeof(float), "axA");
        db = ocl_upload(o->ocl, b, (size_t)bmod * sizeof(float), "axB");
        dout = ocl_alloc(o->ocl, (size_t)n * sizeof(float), "axOut");
        ops_axpby(o, dout, da, 1.7f, db, 0.3f, n, bmod);
        ocl_read(o->ocl, dout, 0, got, (size_t)n * sizeof(float));
        for (i = 0; i < (size_t)n; i++)
            ref[i] = 1.7 * a[i] + 0.3 * b[i % bmod];
        {
            double *gd = G_malloc((size_t)n * sizeof(double));

            for (i = 0; i < (size_t)n; i++)
                gd[i] = got[i];
            cmp_buf(gd, ref, (size_t)n, 1e-6, "axpby");
            G_free(gd);
        }
        G_free(a);
        G_free(b);
        G_free(got);
        G_free(ref);
        ocl_release(o->ocl, &da);
        ocl_release(o->ocl, &db);
        ocl_release(o->ocl, &dout);
    }

    /* act_map: quick_gelu and leaky relu over a wide range. */
    {
        long n = 10000;
        float *x = G_malloc((size_t)n * sizeof(float));
        float *got = G_malloc((size_t)n * sizeof(float));
        double *ref = G_malloc((size_t)n * sizeof(double));
        cl_mem dx, dy;
        size_t i;
        int act;

        for (i = 0; i < (size_t)n; i++)
            x[i] = (float)((i % 200) - 100) * 0.37f; /* -37 .. +37 */
        for (act = CLIPCL_ACT_QGELU; act <= CLIPCL_ACT_LEAKY; act++) {
            double *gd;

            dx = ocl_upload(o->ocl, x, (size_t)n * sizeof(float), "actX");
            dy = ocl_alloc(o->ocl, (size_t)n * sizeof(float), "actY");
            ops_act(o, dx, dy, n, act, 0.1f);
            ocl_read(o->ocl, dy, 0, got, (size_t)n * sizeof(float));
            for (i = 0; i < (size_t)n; i++)
                ref[i] = ref_act(x[i], act, 0.1f);
            gd = G_malloc((size_t)n * sizeof(double));
            for (i = 0; i < (size_t)n; i++)
                gd[i] = got[i];
            cmp_buf(gd, ref, (size_t)n, 1e-6,
                    act == CLIPCL_ACT_QGELU ? "act qgelu" : "act leaky");
            G_free(gd);
            ocl_release(o->ocl, &dx);
            ocl_release(o->ocl, &dy);
        }
        G_free(x);
        G_free(got);
        G_free(ref);
    }

    /* unfold alone: the patchify of a 224 px image, checked directly. */
    {
        int C = 3, H = 224, W = 224, k = 14, s = 14;
        int Ho = H / s, Wo = W / s, L = Ho * Wo;
        float *img = G_malloc((size_t)C * H * W * sizeof(float));
        float *got = G_malloc((size_t)C * k * k * L * sizeof(float));
        cl_mem dimg, dout;
        size_t i;
        int c, p, oy, ox, ii, jj, bad = 0;

        for (i = 0; i < (size_t)C * H * W; i++)
            img[i] = rndf();
        dimg =
            ocl_upload(o->ocl, img, (size_t)C * H * W * sizeof(float), "unfIn");
        dout =
            ocl_alloc(o->ocl, (size_t)C * k * k * L * sizeof(float), "unfOut");
        ops_unfold(o, dimg, C, H, W, k, k, s, s, 0, 0, Ho, Wo, 0, L, dout);
        ocl_read(o->ocl, dout, 0, got, (size_t)C * k * k * L * sizeof(float));
        for (c = 0; c < C; c++)
            for (p = 0; p < L; p++) {
                oy = p / Wo;
                ox = p % Wo;
                for (ii = 0; ii < k; ii++)
                    for (jj = 0; jj < k; jj++)
                        if (got[((size_t)c * k * k + ii * k + jj) * L + p] !=
                            img[((size_t)c * H + oy * s + ii) * W + ox * s +
                                jj])
                            bad++;
            }
        CHECK_MSG(bad == 0, "unfold 224: %d wrong", bad);
        G_free(img);
        G_free(got);
        ocl_release(o->ocl, &dimg);
        ocl_release(o->ocl, &dout);
    }

    /* embed_rows: the token-embedding gather, rows picked at random
     * from a 49408-row table. */
    {
        int V = 49408, C = 768, rows = 77;
        float *table = G_malloc((size_t)V * C * sizeof(float));
        int *ids = G_malloc((size_t)rows * sizeof(int));
        float *got = G_malloc((size_t)rows * C * sizeof(float));
        cl_mem dtable, dids, dout;
        size_t i;
        int r, c, bad = 0;

        for (i = 0; i < (size_t)V * C; i++)
            table[i] = rndf();
        for (r = 0; r < rows; r++)
            ids[r] = (int)(rnd01() * V) % V;
        dtable =
            ocl_upload(o->ocl, table, (size_t)V * C * sizeof(float), "emTable");
        dids = ocl_upload(o->ocl, ids, (size_t)rows * sizeof(cl_int), "emIds");
        dout = ocl_alloc(o->ocl, (size_t)rows * C * sizeof(float), "emOut");
        ops_embed_rows(o, dtable, dids, dout, rows, C);
        ocl_read(o->ocl, dout, 0, got, (size_t)rows * C * sizeof(float));
        for (r = 0; r < rows; r++)
            for (c = 0; c < C; c++)
                if (got[(size_t)r * C + c] != table[(size_t)ids[r] * C + c])
                    bad++;
        CHECK_MSG(bad == 0, "embed_rows: %d wrong", bad);
        G_free(table);
        G_free(ids);
        G_free(got);
        ocl_release(o->ocl, &dtable);
        ocl_release(o->ocl, &dids);
        ocl_release(o->ocl, &dout);
    }
}

/* ---------------- main ---------------- */

int main(void)
{
    jmp_buf jb;
    struct ocl_backend ocl, ocl_cpu, ocl_h;
    struct ops ops, opsc, opsh;
    const char *why = NULL;
    char err[512];

    if (setjmp(jb)) {
        fprintf(stderr, "FAIL (fatal): %s\n", clipcl_errbuf);
        return 1;
    }
    clipcl_jmp = &jb;
    rng_seed(0x5eed20261221ULL);

    if (ocl_init(&ocl, clipcl_test_device(), -1, 0, &why, err, sizeof err) != 0)
        TEST_SKIP(err);
    printf("device: %s [%s], profile %s (%s)\n", ocl.device_name,
           ocl.platform_name, ocl_arch_name(ocl.arch), why);

    ops_init(&ops, &ocl);
    test_gemm_all(&ops);
    patch_case(&ops, 224);
    patch_case(&ops, 336);
    test_row_kernels(&ops);
    test_attention_all(&ops);
    test_geo_kernels(&ops);
    test_misc(&ops);
    ops_free(&ops);
    ocl_free(&ocl);

    /* CPU profile: gemm_cpu_t / gemm_cpu_n and attention_cpu. PoCL when
     * present, else the first device with the profile forced. */
    if (ocl_init(&ocl_cpu, "pocl", -1, 0, &why, err, sizeof err) != 0) {
        if (ocl_init(&ocl_cpu, NULL, OCL_ARCH_CPU, 0, &why, err, sizeof err) !=
            0)
            TEST_SKIP(err);
    }
    printf("cpu-profile device: %s [%s], profile %s (%s)\n",
           ocl_cpu.device_name, ocl_cpu.platform_name,
           ocl_arch_name(ocl_cpu.arch), why);
    ops_init(&opsc, &ocl_cpu);
    gemm_case(&opsc, "cpu_t_qkv", 257, 768, 768, 1, 0, CLIPCL_ACT_NONE, 0, 0,
              0);
    gemm_case(&opsc, "cpu_n_patch", 1024, 256, 588, 0, 0, CLIPCL_ACT_NONE, 0, 0,
              0);
    gemm_case(&opsc, "cpu_t_small_res", 100, 65, 33, 1, 1, CLIPCL_ACT_RELU, 1,
              0, 0);
    attn_case(&opsc, "cpu_attn_257", 257, 16, 64, 0);
    attn_case(&opsc, "cpu_attn_causal_77", 77, 12, 64, 1);
    ops_free(&opsc);
    ocl_free(&ocl_cpu);

    /* precision=fp16: operand B read as half from the second program. */
    if (ocl_init(&ocl_h, clipcl_test_device(), -1, 1, &why, err, sizeof err) ==
        0) {
        printf("fp16-weight device: %s [%s]\n", ocl_h.device_name,
               ocl_h.platform_name);
        ops_init(&opsh, &ocl_h);
        gemm_case(&opsh, "h_small", 100, 65, 33, 1, 0, CLIPCL_ACT_NONE, 0, 0,
                  1);
        gemm_case(&opsh, "h_big_qgelu", 257, 1024, 1024, 1, 1, CLIPCL_ACT_QGELU,
                  0, 0, 1);
        ops_free(&opsh);
        ocl_free(&ocl_h);
    }
    else
        printf("note: fp16-weight program unavailable (%s)\n", err);

    if (getenv("CLIPCL_PROFILE_KERNELS") && *getenv("CLIPCL_PROFILE_KERNELS") &&
        strcmp(getenv("CLIPCL_PROFILE_KERNELS"), "0") != 0)
        ops_report();
    return clipcl_test_done("test_kernels");
}