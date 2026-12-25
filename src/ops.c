/* SPDX-License-Identifier: Unlicense
 * ops.c — host side of the generic tensor kernels (kernels.cl). The GEMM
 * dispatch, the argument plumbing and the profiling follow
 * matching_opencl/src/ops.c, which follows i.sam3.opencl (same author,
 * Unlicense). Added for clipcl: ops_patch_embed (unfold + GEMM),
 * ops_l2norm_rows, ops_rff and ops_topk.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "compat.h"
#include "ops.h"

#define SETARG(k, i, v) ocl_setarg(o->ocl, (k), (i), sizeof(v), &(v), #k)

static struct {
    const char *what;
    double ms;
    long calls;
    double bytes, flops;
} prof[64];
static int nprof;
/* The table is shared by all contexts, which may run in parallel. */
static pthread_mutex_t prof_lock = PTHREAD_MUTEX_INITIALIZER;

void ops_run(struct ocl_backend *ocl, cl_kernel k, int dims, const size_t *g,
             const size_t *l, const char *what, double bytes, double flops)
{
    struct timespec t0, t1;
    long long ns;
    int i;

    clock_gettime(CLOCK_MONOTONIC, &t0);
    ocl_check(
        clEnqueueNDRangeKernel(ocl->queue, k, dims, NULL, g, l, 0, NULL, NULL),
        what);
    if (!ocl->profile)
        return;
    /* Wall clock around clFinish: on rusticl iris the event timestamps
     * are wrong, so time the queue, not the events. Profiling thus
     * serialises the launches, which is the point of the switch. */
    ocl_check(clFinish(ocl->queue), "clFinish");
    clock_gettime(CLOCK_MONOTONIC, &t1);
    ns = (t1.tv_sec - t0.tv_sec) * 1000000000LL + (t1.tv_nsec - t0.tv_nsec);
    pthread_mutex_lock(&prof_lock);
    for (i = 0; i < nprof && strcmp(prof[i].what, what) != 0; i++)
        ;
    if (i == nprof && nprof < 64)
        prof[nprof++].what = what;
    if (i < 64) {
        prof[i].ms += ns * 1e-6;
        prof[i].calls++;
        prof[i].bytes += bytes;
        prof[i].flops += flops;
    }
    pthread_mutex_unlock(&prof_lock);
}

void ops_report(void)
{
    int i;
    double ms = 0, bytes = 0, flops = 0;
    long calls = 0;

    pthread_mutex_lock(&prof_lock);
    for (i = 0; i < nprof; i++) {
        fprintf(stderr,
                "%-16s %9.1f ms %8ld calls %10.1f MiB %8.1f GB/s %9.1f "
                "GFLOP/s\n",
                prof[i].what, prof[i].ms, prof[i].calls,
                prof[i].bytes / (1 << 20), prof[i].bytes / (prof[i].ms * 1e6),
                prof[i].flops / (prof[i].ms * 1e6));
        ms += prof[i].ms;
        bytes += prof[i].bytes;
        flops += prof[i].flops;
        calls += prof[i].calls;
    }
    if (nprof > 1)
        fprintf(stderr,
                "%-16s %9.1f ms %8ld calls %10.1f MiB %8.1f GB/s %9.1f "
                "GFLOP/s\n",
                "TOTAL", ms, calls, bytes / (1 << 20), bytes / (ms * 1e6),
                flops / (ms * 1e6));
    pthread_mutex_unlock(&prof_lock);
}

static void run1d(struct ops *o, cl_kernel k, size_t n, const char *what,
                  double bytes, double flops)
{
    size_t l = 256, g = (n + l - 1) / l * l;

    ops_run(o->ocl, k, 1, &g, &l, what, bytes, flops);
}

static size_t round_up(size_t v, size_t m) { return (v + m - 1) / m * m; }

/* Element counts passed as int to the kernels. */
static cl_int count(long n, const char *what)
{
    if (n < 0 || n > 0x7fffffffL)
        G_fatal_error(_("OpenCL: %s of %ld elements exceeds 2^31"), what, n);
    return (cl_int)n;
}

void ops_init(struct ops *o, struct ocl_backend *ocl)
{
    memset(o, 0, sizeof(*o));
    o->ocl = ocl;
    o->gemm = ocl_kernel(ocl, "gemm");
    o->gemm_big = ocl_kernel(ocl, "gemm_big");
    o->gemm_cpu_t = ocl_kernel(ocl, "gemm_cpu_t");
    o->gemm_cpu_n = ocl_kernel(ocl, "gemm_cpu_n");
    if (ocl->fp16w) {
        /* precision=fp16: the same GEMMs with operand B read as half
         * from the second program; only they may receive half weight
         * buffers (ocl_setarg enforces it). */
        o->gemm_h = ocl_kernel_h(ocl, "gemm");
        o->gemm_big_h = ocl_kernel_h(ocl, "gemm_big");
        o->gemm_cpu_t_h = ocl_kernel_h(ocl, "gemm_cpu_t");
        o->gemm_cpu_n_h = ocl_kernel_h(ocl, "gemm_cpu_n");
    }
    o->layernorm = ocl_kernel(ocl, "layernorm");
    o->l2norm_rows = ocl_kernel(ocl, "l2norm_rows");
    o->softmax_rows = ocl_kernel(ocl, "softmax_rows");
    o->attention = ocl_kernel(ocl, "attention");
    o->attention_cpu = ocl_kernel(ocl, "attention_cpu");
    o->unfold = ocl_kernel(ocl, "unfold");
    o->transpose2d = ocl_kernel(ocl, "transpose2d");
    o->act_map = ocl_kernel(ocl, "act_map");
    o->axpby = ocl_kernel(ocl, "axpby");
    o->embed_rows = ocl_kernel(ocl, "embed_rows");
    o->rff = ocl_kernel(ocl, "rff");
    o->topk = ocl_kernel(ocl, "topk");
}

void ops_free(struct ops *o)
{
    cl_kernel *ks[] = {
        &o->gemm,          &o->gemm_big,    &o->gemm_cpu_t,   &o->gemm_cpu_n,
        &o->gemm_h,        &o->gemm_big_h,  &o->gemm_cpu_t_h, &o->gemm_cpu_n_h,
        &o->layernorm,     &o->l2norm_rows, &o->softmax_rows, &o->attention,
        &o->attention_cpu, &o->unfold,      &o->transpose2d,  &o->act_map,
        &o->axpby,         &o->embed_rows,  &o->rff,          &o->topk};
    size_t i;

    if (!o->ocl)
        return;
    for (i = 0; i < sizeof(ks) / sizeof(*ks); i++)
        if (*ks[i])
            clReleaseKernel(*ks[i]);
    ocl_release(o->ocl, &o->scratch);
    memset(o, 0, sizeof(*o));
}

void ops_reset(struct ops *o)
{
    ocl_release(o->ocl, &o->scratch);
    o->scratch_bytes = 0;
}

struct opnd ops_mat(cl_mem buf, long off, int ld)
{
    struct opnd m = {buf, off, ld, 0, 0};

    return m;
}

struct opnd ops_bmat(cl_mem buf, long off, int ld, long s0, long s1)
{
    struct opnd m = {buf, off, ld, s0, s1};

    return m;
}

void ops_gemm(struct ops *o, int M, int N, int K, struct opnd A, struct opnd B,
              int transb, struct opnd C, int nb, int nb1, cl_mem bias,
              int biasrow, cl_mem R, long roff, float alpha, int act,
              float slope)
{
    cl_int cM = M, cN = N, cK = K, ct = transb, cnb1 = nb1, cact = act;
    cl_int cbr = biasrow;
    cl_long croff = roff;
    cl_float calpha = alpha, cslope = slope;
    size_t g[3], l[3] = {16, 16, 1};
    /* The 128 x 128 float4 kernel needs every A/B row start 16-byte
     * aligned; small or misaligned products use the generic kernel. */
    int big = M >= 128 && N >= 64 && K % 4 == 0 && A.ld % 4 == 0 &&
              A.off % 4 == 0 && A.s0 % 4 == 0 && A.s1 % 4 == 0 &&
              B.ld % 4 == 0 && B.off % 4 == 0 && B.s0 % 4 == 0 && B.s1 % 4 == 0;
    int tile = big ? 128 : 64;
    int half = o->ocl->fp16w && ocl_is_half(o->ocl, B.buf);
    int cpu = o->ocl->arch == OCL_ARCH_CPU;
    cl_kernel k;
    const char *what;
    double bytes, flops;

    if (cpu) {
        /* No local memory on a CPU device (PoCL runs GPU-shaped
         * local-memory kernels at about 1 % of peak). */
        k = transb ? (half ? o->gemm_cpu_t_h : o->gemm_cpu_t)
                   : (half ? o->gemm_cpu_n_h : o->gemm_cpu_n);
        what = transb ? "gemm_cpu_t" : "gemm_cpu_n";
    }
    else if (big) {
        k = half ? o->gemm_big_h : o->gemm_big;
        what = "gemm_big";
    }
    else {
        k = half ? o->gemm_h : o->gemm;
        what = "gemm";
    }

    SETARG(k, 0, cM);
    SETARG(k, 1, cN);
    SETARG(k, 2, cK);
    SETARG(k, 3, A.buf);
    SETARG(k, 4, A.off);
    SETARG(k, 5, A.ld);
    SETARG(k, 6, A.s0);
    SETARG(k, 7, A.s1);
    SETARG(k, 8, B.buf);
    SETARG(k, 9, B.off);
    SETARG(k, 10, B.ld);
    SETARG(k, 11, B.s0);
    SETARG(k, 12, B.s1);
    SETARG(k, 13, ct);
    SETARG(k, 14, C.buf);
    SETARG(k, 15, C.off);
    SETARG(k, 16, C.ld);
    SETARG(k, 17, C.s0);
    SETARG(k, 18, C.s1);
    SETARG(k, 19, cnb1);
    SETARG(k, 20, bias);
    SETARG(k, 21, cbr);
    SETARG(k, 22, R);
    SETARG(k, 23, croff);
    SETARG(k, 24, calpha);
    SETARG(k, 25, cact);
    SETARG(k, 26, cslope);
    flops = 2.0 * M * N * K * nb;
    /* Each operand read once and C written once (read too with a
     * residual); a B shared by the whole batch counts once. */
    bytes = 4.0 * M * K * nb +
            (half ? 2.0 : 4.0) * K * N * ((B.s0 || B.s1) ? nb : 1) +
            4.0 * M * N * nb * (R ? 2 : 1) +
            (bias ? 4.0 * (biasrow ? M : N) : 0.0);
    if (cpu) {
        /* One work-item per 2 x 4 (transb) or 4 x 8 output block; the
         * work-group size is left to the driver. */
        g[0] = transb ? (size_t)(N + 3) / 4 : (size_t)(N + 7) / 8;
        g[1] = transb ? (size_t)(M + 1) / 2 : (size_t)(M + 3) / 4;
        g[2] = (size_t)nb;
        ops_run(o->ocl, k, 3, g, NULL, what, bytes, flops);
        return;
    }
    g[0] = (size_t)((N + tile - 1) / tile) * 16;
    g[1] = (size_t)((M + tile - 1) / tile) * 16;
    g[2] = (size_t)nb;
    ops_run(o->ocl, k, 3, g, l, what, bytes, flops);
}

void ops_linear(struct ops *o, int rows, int in, int out, cl_mem X, long xoff,
                cl_mem W, cl_mem b, cl_mem Y, long yoff, int act, float slope,
                int residual)
{
    ops_gemm(o, rows, out, in, ops_mat(X, xoff, in), ops_mat(W, 0, in), 1,
             ops_mat(Y, yoff, out), 1, 1, b, 0, residual ? Y : NULL, yoff, 1.0f,
             act, slope);
}

void ops_unfold(struct ops *o, cl_mem in, int C, int H, int W, int kh, int kw,
                int sy, int sx, int py, int px, int Ho, int Wo, int l0, int n,
                cl_mem out)
{
    cl_kernel k = o->unfold;
    cl_int v[13] = {C, H, W, kh, kw, sy, sx, py, px, Ho, Wo, l0, n};
    size_t gs[2] = {round_up((size_t)n, 64), (size_t)C * kh * kw},
           ls[2] = {64, 1};
    int i;

    SETARG(k, 0, in);
    for (i = 0; i < 13; i++)
        SETARG(k, 1 + i, v[i]);
    SETARG(k, 14, out);
    /* Writes the unfolded block, reads the input (approximated by its
     * size); pure data movement, no arithmetic. */
    ops_run(o->ocl, k, 2, gs, ls, "unfold",
            4.0 * ((double)C * kh * kw * n + (double)C * H * W), 0.0);
}

void ops_patch_embed(struct ops *o, cl_mem in, int C, int H, int W, cl_mem wt,
                     int K, int k, int s, cl_mem out)
{
    int Ho, Wo, L, Kd = C * k * k;
    size_t need;

    if (H % s || W % s || (H - k) % s || (W - k) % s)
        G_fatal_error(
            _("OpenCL: patch embed of %dx%d with kernel %d stride %d does "
              "not divide exactly"),
            H, W, k, s);
    Ho = (H - k) / s + 1;
    Wo = (W - k) / s + 1;
    L = Ho * Wo;
    /* The im2col buffer, grown on demand (224 px: 588 x 256 floats,
     * 336 px: 588 x 576). */
    need = (size_t)Kd * L * sizeof(float);
    if (o->scratch_bytes < need) {
        ocl_release(o->ocl, &o->scratch);
        o->scratch = ocl_alloc(o->ocl, need, "patch-embed im2col");
        o->scratch_bytes = need;
    }
    ops_unfold(o, in, C, H, W, k, k, s, s, 0, 0, Ho, Wo, 0, L, o->scratch);
    /* W (K, C k k) times the unfolded patches: one GEMM, no bias (CLIP's
     * patch-embed conv has none). */
    ops_gemm(o, K, L, Kd, ops_mat(wt, 0, Kd), ops_mat(o->scratch, 0, L), 0,
             ops_mat(out, 0, L), 1, 1, NULL, 0, NULL, 0, 1.0f, CLIPCL_ACT_NONE,
             0.0f);
}

/* Work-group size of the row kernels: up to 256, a power of two. */
static size_t row_group(int L)
{
    size_t l = 32;

    while (l < 256 && (int)l < L)
        l *= 2;
    return l;
}

void ops_layernorm(struct ops *o, long rows, int C, cl_mem X, cl_mem Y,
                   cl_mem g, cl_mem b, float eps, int act, float slope)
{
    cl_kernel k = o->layernorm;
    cl_int cC = C, cact = act;
    cl_float ceps = eps, cs = slope;
    size_t ls = row_group(C), gs = rows * ls;

    SETARG(k, 0, X);
    SETARG(k, 1, Y);
    SETARG(k, 2, g);
    SETARG(k, 3, b);
    SETARG(k, 4, cC);
    SETARG(k, 5, ceps);
    SETARG(k, 6, cact);
    SETARG(k, 7, cs);
    ops_run(o->ocl, k, 1, &gs, &ls, "layernorm",
            8.0 * rows * C + (g ? 4.0 * C : 0.0) + (b ? 4.0 * C : 0.0),
            5.0 * rows * C);
}

void ops_l2norm_rows(struct ops *o, long rows, int C, cl_mem X, cl_mem Y,
                     float eps)
{
    cl_kernel k = o->l2norm_rows;
    cl_int cC = C;
    cl_float ceps = eps;
    size_t ls = row_group(C), gs = rows * ls;

    SETARG(k, 0, X);
    SETARG(k, 1, Y);
    SETARG(k, 2, cC);
    SETARG(k, 3, ceps);
    ops_run(o->ocl, k, 1, &gs, &ls, "l2norm_rows", 8.0 * rows * C,
            3.0 * rows * C);
}

void ops_softmax_rows(struct ops *o, cl_mem S, long rows, int L, float scale)
{
    cl_kernel k = o->softmax_rows;
    cl_int cL = L;
    cl_float cs = scale;
    size_t ls = row_group(L), gs = rows * ls;

    SETARG(k, 0, S);
    SETARG(k, 1, cL);
    SETARG(k, 2, cs);
    ops_run(o->ocl, k, 1, &gs, &ls, "softmax_rows", 8.0 * rows * L,
            5.0 * rows * L);
}

void ops_attention(struct ops *o, struct opnd Q, struct opnd K, struct opnd V,
                   struct opnd O, int Nq, int Nk, int nh, int d, float scale,
                   cl_mem kmask, int causal)
{
    /* CPU: one work-item per (query, head) with no local memory; GPU:
     * the blocked flash kernel, 16 x 16 per (query block, head). */
    int cpu = o->ocl->arch == OCL_ARCH_CPU;
    cl_kernel k = cpu ? o->attention_cpu : o->attention;
    cl_int cNq = Nq, cNk = Nk, cd = d, ccausal = causal;
    cl_float cs = scale;
    size_t gs[3], ls[3] = {16, 16, 1};

    if (d < 1 || d > OPS_MAX_HEAD_DIM)
        G_fatal_error(_("OpenCL: attention head dimension %d not in 1..%d"), d,
                      OPS_MAX_HEAD_DIM);
    SETARG(k, 0, Q.buf);
    SETARG(k, 1, Q.off);
    SETARG(k, 2, Q.ld);
    SETARG(k, 3, K.buf);
    SETARG(k, 4, K.off);
    SETARG(k, 5, K.ld);
    SETARG(k, 6, V.buf);
    SETARG(k, 7, V.off);
    SETARG(k, 8, V.ld);
    SETARG(k, 9, O.buf);
    SETARG(k, 10, O.off);
    SETARG(k, 11, O.ld);
    SETARG(k, 12, cNq);
    SETARG(k, 13, cNk);
    SETARG(k, 14, cd);
    SETARG(k, 15, cs);
    SETARG(k, 16, kmask);
    SETARG(k, 17, ccausal);
    if (cpu) {
        gs[0] = (size_t)Nq;
        gs[1] = (size_t)nh;
        gs[2] = 1;
        ops_run(o->ocl, k, 3, gs, NULL, "attention_cpu",
                4.0 * nh * (2.0 * Nq * d + 2.0 * Nk * d),
                4.0 * Nq * Nk * d * nh);
        return;
    }
    gs[0] = 16;
    gs[1] = round_up(Nq, 16);
    gs[2] = (size_t)nh;
    ops_run(o->ocl, k, 3, gs, ls, "attention",
            4.0 * nh * (2.0 * Nq * d + 2.0 * Nk * d), 4.0 * Nq * Nk * d * nh);
}

void ops_transpose2d(struct ops *o, cl_mem in, cl_mem out, int R, int C,
                     int batches, long out_off)
{
    cl_kernel k = o->transpose2d;
    cl_int cR = R, cC = C;
    cl_long cout = out_off;
    size_t gs[3] = {round_up((size_t)C, 16), round_up((size_t)R, 16),
                    (size_t)batches};
    size_t ls[3] = {16, 16, 1};

    SETARG(k, 0, in);
    SETARG(k, 1, out);
    SETARG(k, 2, cR);
    SETARG(k, 3, cC);
    SETARG(k, 4, cout);
    ops_run(o->ocl, k, 3, gs, ls, "transpose2d", 8.0 * R * C * batches, 0.0);
}

void ops_act(struct ops *o, cl_mem X, cl_mem Y, long n, int act, float slope)
{
    cl_int cn = count(n, "act"), cact = act;
    cl_float cs = slope;
    cl_kernel k = o->act_map;

    SETARG(k, 0, X);
    SETARG(k, 1, Y);
    SETARG(k, 2, cn);
    SETARG(k, 3, cact);
    SETARG(k, 4, cs);
    run1d(o, k, cn, "act", 8.0 * cn, 4.0 * cn);
}

void ops_axpby(struct ops *o, cl_mem out, cl_mem a, float alpha, cl_mem b,
               float beta, long n, int bmod)
{
    cl_int cn = count(n, "axpby"), cbm = bmod;
    cl_float ca = alpha, cb = beta;
    cl_kernel k = o->axpby;

    SETARG(k, 0, out);
    SETARG(k, 1, a);
    SETARG(k, 2, ca);
    SETARG(k, 3, b);
    SETARG(k, 4, cb);
    SETARG(k, 5, cn);
    SETARG(k, 6, cbm);
    run1d(o, k, cn, "axpby", (b ? 12.0 : 8.0) * cn, cn);
}

void ops_embed_rows(struct ops *o, cl_mem table, cl_mem ids, cl_mem out,
                    int rows, int C)
{
    cl_kernel k = o->embed_rows;
    cl_int crows = rows, cC = C;
    size_t gs[2] = {(size_t)rows, (size_t)C};

    SETARG(k, 0, table);
    SETARG(k, 1, ids);
    SETARG(k, 2, out);
    SETARG(k, 3, crows);
    SETARG(k, 4, cC);
    /* One table read and one write per element. */
    ops_run(o->ocl, k, 2, gs, NULL, "embed_rows", 8.0 * rows * C, 0.0);
}

void ops_rff(struct ops *o, cl_mem V, cl_mem B, cl_mem Out, int n, int E)
{
    cl_kernel k = o->rff;
    cl_int cn = count(n, "rff points"), cE = E;
    size_t gs[2] = {(size_t)E, (size_t)n};

    SETARG(k, 0, V);
    SETARG(k, 1, B);
    SETARG(k, 2, Out);
    SETARG(k, 3, cn);
    SETARG(k, 4, cE);
    /* Reads V and B once per (point, frequency) pair approximately:
     * 2 floats of V and 2 of B read, 2 written. */
    ops_run(o->ocl, k, 2, gs, NULL, "rff", 16.0 * n * E, 4.0 * n * E);
}

void ops_topk(struct ops *o, cl_mem S, long lds, cl_mem Vals, cl_mem Idxs,
              int n, int k, int rows)
{
    cl_kernel krn = o->topk;
    cl_int cn = count(n, "topk row length"), ck = k, crows = rows;
    cl_long clds = lds;
    size_t gs = (size_t)rows * 256, ls = 256;

    if (k < 1 || k > 32)
        G_fatal_error(_("OpenCL: topk k=%d not in 1..32"), k);
    if (n < 1 || rows < 1)
        G_fatal_error(_("OpenCL: topk n=%d rows=%d"), n, rows);
    SETARG(krn, 0, S);
    SETARG(krn, 1, clds);
    SETARG(krn, 2, Vals);
    SETARG(krn, 3, Idxs);
    SETARG(krn, 4, cn);
    SETARG(krn, 5, ck);
    SETARG(krn, 6, crows);
    /* Each item reads its strided chunk once (n floats per row total),
     * the merge rounds read local memory only. */
    ops_run(o->ocl, krn, 1, &gs, &ls, "topk", 4.0 * n * rows, 0.0);
}