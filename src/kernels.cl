/* SPDX-License-Identifier: Unlicense
 * kernels.cl — OpenCL kernels of libclipcl (CLIP ViT-L/14, GeoCLIP,
 * StreetCLIP). OpenCL C 1.1/1.2, float32 arithmetic.
 *
 * The GEMM family (gemm, gemm_big, gemm_cpu_t, gemm_cpu_n), the epilogue
 * plumbing and the flash-style attention come from i.sam3.opencl via
 * i.coregistration.opencl (matching_opencl/src/kernels/ops.cl, same
 * author, Unlicense); LayerNorm, softmax, unfold, transpose2d and axpby
 * follow the same lineage. Added here: ACT_QGELU (CLIP's quick_gelu),
 * a causal flag on attention (the text tower), l2norm_rows (F.normalize),
 * rff (GeoCLIP's gaussian_encoding) and topk (torch.topk semantics:
 * descending, equal values in ascending index order).
 *
 * Two layouts are used. Image-like tensors are channel-major (C, H, W),
 * as PyTorch's NCHW without the batch axis. Token sequences are
 * token-major (rows = tokens, columns = channels), which makes every
 * nn.Linear and 1x1 convolution on tokens a row-major GEMM against the
 * PyTorch [out, in] weight; transpose2d converts between the two.
 *
 * Element-wise kernels index with 32-bit integers where the host keeps
 * tensors below 2^31 elements: 64-bit division is emulated on GPUs.
 */

/* Activation codes: keep in sync with ops.h. */
#define ACT_NONE 0
#define ACT_GELU 1      /* Exact (erf) GELU, torch's default. */
#define ACT_RELU 2
#define ACT_LEAKY 3     /* LeakyReLU, negative slope given as parameter. */
#define ACT_GELU_TANH 4
#define ACT_QGELU 5     /* quick_gelu: x * sigmoid(1.702 x), CLIP's MLP. */

/* Storage of the GEMM operand B. Built with -DCLIPCL_BHALF
 * (precision=fp16), the weight matrices are IEEE half read with
 * vload_half, which is core OpenCL and needs no cl_khr_fp16; the
 * arithmetic stays float. */
#ifdef CLIPCL_BHALF
#define BTYPE half
#define LDB(p) vload_half(0, p)
#define LDB4(p) convert_float4(vload_half4(0, p))
#define LDB8(p) convert_float8(vload_half8(0, p))
#else
#define BTYPE float
#define LDB(p) ((p)[0])
#define LDB4(p) vload4(0, p)
#define LDB8(p) vload8(0, p)
#endif

float apply_act(float v, const int act, const float slope)
{
    switch (act) {
    case ACT_GELU:
        return 0.5f * v * (1.0f + erf(v * 0.70710678118654752f));
    case ACT_RELU:
        return fmax(v, 0.0f);
    case ACT_LEAKY:
        return v >= 0.0f ? v : slope * v;
    case ACT_GELU_TANH:
        return 0.5f * v *
               (1.0f + tanh(0.79788456080286536f * (v + 0.044715f * v * v * v)));
    case ACT_QGELU:
        /* torch quick_gelu: x * sigmoid(1.702 * x); the division form
         * stays finite for large |x| (exp(-1.702 x) overflows to inf,
         * the ratio goes to 0 or 1 as it must). */
        return v * (1.0f / (1.0f + exp(-1.702f * v)));
    }
    return v;
}

/* Batched GEMM: C = act(alpha * A * op(B) + bias) + R.
 *
 * A is M x K row-major (lda). With transb != 0, B is stored N x K (the
 * PyTorch Linear weight layout, B(k, n) = B[n * ldb + k]); otherwise B
 * is K x N (B(k, n) = B[k * ldb + n]). Batch index b = get_group_id(2)
 * is split into (b / nb1, b % nb1), each part with its own element
 * stride per operand; a stride of 0 shares an operand across that batch
 * axis. Element offsets aoff/boff/coff/roff select sub-matrices of the
 * buffers. bias is indexed by column (biasrow 0) or by row (biasrow 1,
 * for the channel-major W x X products of 1x1 convolutions). R, when
 * used, has C's layout and may alias C for in-place residual updates.
 *
 * Generic version: 64 x 64 output tile per work-group of 16 x 16 items,
 * each item computing a 4 x 4 register block. */
__kernel __attribute__((reqd_work_group_size(16, 16, 1))) void
gemm(const int M, const int N, const int K, __global const float *A,
     const long aoff, const int lda, const long sa0, const long sa1,
     __global const BTYPE *B, const long boff, const int ldb, const long sb0,
     const long sb1, const int transb, __global float *C, const long coff,
     const int ldc, const long sc0, const long sc1, const int nb1,
     __global const float *bias, const int biasrow, __global const float *R,
     const long roff, const float alpha, const int act, const float slope)
{
    __local float As[16][65];
    __local float Bs[16][65];
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int tid = ty * 16 + tx;
    const int n0 = get_group_id(0) * 64, m0 = get_group_id(1) * 64;
    const int b = get_group_id(2);
    const long b0 = b / nb1, b1 = b % nb1;
    float acc[4][4];
    int i, j, k, l;

    A += aoff + b0 * sa0 + b1 * sa1;
    B += boff + b0 * sb0 + b1 * sb1;
    C += coff + b0 * sc0 + b1 * sc1;
    if (R)
        R += roff + b0 * sc0 + b1 * sc1;

    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 16) {
        for (l = 0; l < 4; l++) {
            const int idx = tid + l * 256;
            const int r = idx >> 4, c = idx & 15;
            const int gm = m0 + r, gk = k0 + c;

            As[c][r] = (gm < M && gk < K) ? A[(long)gm * lda + gk] : 0.0f;
            if (transb) {
                const int gn = n0 + r;

                Bs[c][r] =
                    (gn < N && gk < K) ? LDB(B + (long)gn * ldb + gk) : 0.0f;
            }
            else {
                const int kk = idx >> 6, nn = idx & 63;
                const int gk2 = k0 + kk, gn = n0 + nn;

                Bs[kk][nn] =
                    (gn < N && gk2 < K) ? LDB(B + (long)gk2 * ldb + gn) : 0.0f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (k = 0; k < 16; k++) {
            float a[4], bb[4];

            for (i = 0; i < 4; i++)
                a[i] = As[k][ty + 16 * i];
            for (j = 0; j < 4; j++)
                bb[j] = Bs[k][tx + 16 * j];
            for (i = 0; i < 4; i++)
                for (j = 0; j < 4; j++)
                    acc[i][j] = mad(a[i], bb[j], acc[i][j]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (i = 0; i < 4; i++) {
        const int m = m0 + ty + 16 * i;

        if (m >= M)
            continue;
        for (j = 0; j < 4; j++) {
            const int n = n0 + tx + 16 * j;
            float v;

            if (n >= N)
                continue;
            v = alpha * acc[i][j];
            if (bias)
                v += bias[biasrow ? m : n];
            v = apply_act(v, act, slope);
            if (R)
                v += R[(long)m * ldc + n];
            C[(long)m * ldc + n] = v;
        }
    }
}

/* Epilogue of gemm_big: one row of an 8 x 8 register block. */
void store_row8(__global float *C, __global const float *R,
                __global const float *bias, const int biasrow, const int m,
                const int n, const int M, const int N, const int ldc,
                const float alpha, const int act, const float slope,
                const float4 lo, const float4 hi)
{
    const float v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};

    if (m >= M)
        return;
    for (int j = 0; j < 8; j++) {
        float x;

        if (n + j >= N)
            return;
        x = alpha * v[j];
        if (bias)
            x += bias[biasrow ? m : n + j];
        x = apply_act(x, act, slope);
        if (R)
            x += R[(long)m * ldc + n + j];
        C[(long)m * ldc + n + j] = x;
    }
}

/* Rank-1 update of the 8 x 8 block row r from A column value s. */
#define ROW_FMA(r, s)                                                          \
    c##r##0 = mad((float4)(s), b0, c##r##0);                                   \
    c##r##1 = mad((float4)(s), b1, c##r##1)

/* Same contract as gemm, for large, 16-byte aligned operands: 128 x 128
 * output tile per 16 x 16 work-group, 8 x 8 register block per item
 * held in explicit float4 accumulators (private arrays of that size end
 * up in scratch memory with Mesa, costing a factor of 70), float4 loads.
 * Requires K, lda, ldb and all A/B offsets and batch strides to be
 * multiples of 4 (checked by the host). */
__kernel __attribute__((reqd_work_group_size(16, 16, 1))) void
gemm_big(const int M, const int N, const int K, __global const float *A,
         const long aoff, const int lda, const long sa0, const long sa1,
         __global const BTYPE *B, const long boff, const int ldb,
         const long sb0, const long sb1, const int transb, __global float *C,
         const long coff, const int ldc, const long sc0, const long sc1,
         const int nb1, __global const float *bias, const int biasrow,
         __global const float *R, const long roff, const float alpha,
         const int act, const float slope)
{
    __local float As[16][132];
    __local float Bs[16][132];
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int tid = ty * 16 + tx;
    const int n0 = get_group_id(0) * 128, m0 = get_group_id(1) * 128;
    const int b = get_group_id(2);
    const long bb0 = b / nb1, bb1 = b % nb1;
    float4 c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    float4 c20 = 0.0f, c21 = 0.0f, c30 = 0.0f, c31 = 0.0f;
    float4 c40 = 0.0f, c41 = 0.0f, c50 = 0.0f, c51 = 0.0f;
    float4 c60 = 0.0f, c61 = 0.0f, c70 = 0.0f, c71 = 0.0f;

    A += aoff + bb0 * sa0 + bb1 * sa1;
    B += boff + bb0 * sb0 + bb1 * sb1;
    C += coff + bb0 * sc0 + bb1 * sc1;
    if (R)
        R += roff + bb0 * sc0 + bb1 * sc1;

    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int l = 0; l < 2; l++) {
            const int idx = tid + l * 256;
            const int r = idx >> 2, kq = (idx & 3) * 4;
            const int gm = m0 + r, gk = k0 + kq;
            float4 v = 0.0f;

            if (gm < M && gk < K)
                v = vload4(0, A + (long)gm * lda + gk);
            As[kq][r] = v.x;
            As[kq + 1][r] = v.y;
            As[kq + 2][r] = v.z;
            As[kq + 3][r] = v.w;

            if (transb) {
                const int gn = n0 + r;

                v = 0.0f;
                if (gn < N && gk < K)
                    v = LDB4(B + (long)gn * ldb + gk);
                Bs[kq][r] = v.x;
                Bs[kq + 1][r] = v.y;
                Bs[kq + 2][r] = v.z;
                Bs[kq + 3][r] = v.w;
            }
            else {
                const int kk = idx >> 5, nq = (idx & 31) * 4;
                const int gk2 = k0 + kk, gn = n0 + nq;

                v = 0.0f;
                if (gk2 < K) {
                    __global const BTYPE *bp = B + (long)gk2 * ldb + gn;

                    if (gn + 3 < N)
                        v = LDB4(bp);
                    else {
                        if (gn < N)
                            v.x = LDB(bp);
                        if (gn + 1 < N)
                            v.y = LDB(bp + 1);
                        if (gn + 2 < N)
                            v.z = LDB(bp + 2);
                    }
                }
                vstore4(v, 0, &Bs[kk][nq]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int k = 0; k < 16; k++) {
            const float4 a0 = vload4(0, &As[k][ty * 8]);
            const float4 a1 = vload4(0, &As[k][ty * 8 + 4]);
            const float4 b0 = vload4(0, &Bs[k][tx * 8]);
            const float4 b1 = vload4(0, &Bs[k][tx * 8 + 4]);

            ROW_FMA(0, a0.x);
            ROW_FMA(1, a0.y);
            ROW_FMA(2, a0.z);
            ROW_FMA(3, a0.w);
            ROW_FMA(4, a1.x);
            ROW_FMA(5, a1.y);
            ROW_FMA(6, a1.z);
            ROW_FMA(7, a1.w);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

#define STORE(r)                                                               \
    store_row8(C, R, bias, biasrow, m0 + ty * 8 + r, n0 + tx * 8, M, N, ldc,  \
               alpha, act, slope, c##r##0, c##r##1)
    STORE(0);
    STORE(1);
    STORE(2);
    STORE(3);
    STORE(4);
    STORE(5);
    STORE(6);
    STORE(7);
#undef STORE
}

/* Epilogue shared by the CPU GEMMs: one output element. */
void store_one(__global float *C, __global const float *R,
               __global const float *bias, const int biasrow, const int m,
               const int n, const int ldc, const float alpha, const int act,
               const float slope, const float v)
{
    float x = alpha * v;

    if (bias)
        x += bias[biasrow ? m : n];
    x = apply_act(x, act, slope);
    if (R)
        x += R[(long)m * ldc + n];
    C[(long)m * ldc + n] = x;
}

float hsum8(const float8 v)
{
    const float4 s = v.lo + v.hi;

    return s.x + s.y + s.z + s.w;
}

/* CPU GEMMs (profile=cpu), same contract as gemm. No local memory and
 * no barriers, which PoCL turns into slow scalar loops: each
 * work-item owns a register block and streams the contiguous axis with
 * float8 loads. The float8 fast path needs the operand elements 16-byte
 * aligned (row strides, offsets and batch strides multiples of 8);
 * misaligned products take the scalar path, which is always correct.
 *
 * transb != 0 (B stored N x K, the Linear weight layout): work-item
 * (n / 4, m / 2) computes 2 x 4 outputs, dot products along K. */
__kernel void gemm_cpu_t(const int M, const int N, const int K,
                         __global const float *A, const long aoff,
                         const int lda, const long sa0, const long sa1,
                         __global const BTYPE *B, const long boff,
                         const int ldb, const long sb0, const long sb1,
                         const int transb, __global float *C, const long coff,
                         const int ldc, const long sc0, const long sc1,
                         const int nb1, __global const float *bias,
                         const int biasrow, __global const float *R,
                         const long roff, const float alpha, const int act,
                         const float slope)
{
    const int n0 = get_global_id(0) * 4, m0 = get_global_id(1) * 2;
    const int b = get_global_id(2);
    const long bb0 = b / nb1, bb1 = b % nb1;
    float8 s[2][4];
    float t[2][4];
    int i, j, k;

    if (m0 >= M || n0 >= N)
        return;
    A += aoff + bb0 * sa0 + bb1 * sa1;
    B += boff + bb0 * sb0 + bb1 * sb1;
    C += coff + bb0 * sc0 + bb1 * sc1;
    if (R)
        R += roff + bb0 * sc0 + bb1 * sc1;

    for (i = 0; i < 2; i++)
        for (j = 0; j < 4; j++)
            s[i][j] = 0.0f;
    if (m0 + 1 < M && n0 + 3 < N && lda % 8 == 0 && ldb % 8 == 0 &&
        aoff % 8 == 0 && boff % 8 == 0 && sa0 % 8 == 0 && sa1 % 8 == 0 &&
        sb0 % 8 == 0 && sb1 % 8 == 0) {
        for (k = 0; k + 8 <= K; k += 8) {
            const float8 a0 = vload8(0, A + (long)m0 * lda + k);
            const float8 a1 = vload8(0, A + (long)(m0 + 1) * lda + k);

            for (j = 0; j < 4; j++) {
                const float8 bv = LDB8(B + (long)(n0 + j) * ldb + k);

                s[0][j] = mad(a0, bv, s[0][j]);
                s[1][j] = mad(a1, bv, s[1][j]);
            }
        }
    }
    else
        k = 0;
    for (i = 0; i < 2; i++)
        for (j = 0; j < 4; j++) {
            const int m = m0 + i, n = n0 + j;
            float v = hsum8(s[i][j]);
            int kk;

            if (m >= M || n >= N)
                continue;
            for (kk = k; kk < K; kk++)
                v = mad(A[(long)m * lda + kk], LDB(B + (long)n * ldb + kk), v);
            t[i][j] = v;
            store_one(C, R, bias, biasrow, m, n, ldc, alpha, act, slope,
                      t[i][j]);
        }
}

/* transb == 0 (B stored K x N): work-item (n / 8, m / 4) computes 4 x 8
 * outputs, one float8 row of B per step of K; A is read scalar. */
__kernel void gemm_cpu_n(const int M, const int N, const int K,
                         __global const float *A, const long aoff,
                         const int lda, const long sa0, const long sa1,
                         __global const BTYPE *B, const long boff,
                         const int ldb, const long sb0, const long sb1,
                         const int transb, __global float *C, const long coff,
                         const int ldc, const long sc0, const long sc1,
                         const int nb1, __global const float *bias,
                         const int biasrow, __global const float *R,
                         const long roff, const float alpha, const int act,
                         const float slope)
{
    const int n0 = get_global_id(0) * 8, m0 = get_global_id(1) * 4;
    const int b = get_global_id(2);
    const long bb0 = b / nb1, bb1 = b % nb1;
    float8 c[4];
    int i, j, k;

    if (m0 >= M || n0 >= N)
        return;
    A += aoff + bb0 * sa0 + bb1 * sa1;
    B += boff + bb0 * sb0 + bb1 * sb1;
    C += coff + bb0 * sc0 + bb1 * sc1;
    if (R)
        R += roff + bb0 * sc0 + bb1 * sc1;

    for (i = 0; i < 4; i++)
        c[i] = 0.0f;
    if (n0 + 7 < N && ldb % 8 == 0 && boff % 8 == 0 && sb0 % 8 == 0 &&
        sb1 % 8 == 0) {
        for (k = 0; k < K; k++) {
            const float8 bv = LDB8(B + (long)k * ldb + n0);

            for (i = 0; i < 4; i++)
                if (m0 + i < M)
                    c[i] =
                        mad((float8)(A[(long)(m0 + i) * lda + k]), bv, c[i]);
        }
        for (i = 0; i < 4 && m0 + i < M; i++) {
            const float v[8] = {c[i].s0, c[i].s1, c[i].s2, c[i].s3,
                                c[i].s4, c[i].s5, c[i].s6, c[i].s7};

            for (j = 0; j < 8; j++)
                store_one(C, R, bias, biasrow, m0 + i, n0 + j, ldc, alpha,
                          act, slope, v[j]);
        }
        return;
    }
    for (i = 0; i < 4 && m0 + i < M; i++)
        for (j = 0; j < 8 && n0 + j < N; j++) {
            float v = 0.0f;

            for (k = 0; k < K; k++)
                v = mad(A[(long)(m0 + i) * lda + k],
                        LDB(B + (long)k * ldb + n0 + j), v);
            store_one(C, R, bias, biasrow, m0 + i, n0 + j, ldc, alpha, act,
                      slope, v);
        }
}

/* The other kernels are not needed in the half-precision GEMM
 * program. */
#ifndef CLIPCL_GEMM_ONLY

/* Sum and max of val over a work-group of n items (power of two). */
float wg_sum(float val, __local float *scratch, const int n)
{
    const int lid = get_local_id(0);

    scratch[lid] = val;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = n / 2; s > 0; s >>= 1) {
        if (lid < s)
            scratch[lid] += scratch[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    val = scratch[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return val;
}

float wg_max(float val, __local float *scratch, const int n)
{
    const int lid = get_local_id(0);

    scratch[lid] = val;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = n / 2; s > 0; s >>= 1) {
        if (lid < s)
            scratch[lid] = fmax(scratch[lid], scratch[lid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    val = scratch[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return val;
}

/* Row-wise LayerNorm over C channels (token-major), Y may alias X; g and
 * bt NULL for no affine part. The work-group size (a power of two up to
 * 256) is the local size chosen by the host. */
__kernel void layernorm(__global const float *X, __global float *Y,
                        __global const float *g, __global const float *bt,
                        const int C, const float eps, const int act,
                        const float slope)
{
    __local float scratch[256];
    const int lid = get_local_id(0), n = get_local_size(0);
    const long row = get_group_id(0);
    __global const float *x = X + row * C;
    __global float *y = Y + row * C;
    float s = 0.0f, mean, var;
    int c;

    for (c = lid; c < C; c += n)
        s += x[c];
    mean = wg_sum(s, scratch, n) / C;
    s = 0.0f;
    for (c = lid; c < C; c += n) {
        const float d = x[c] - mean;

        s += d * d;
    }
    var = wg_sum(s, scratch, n) / C;
    s = rsqrt(var + eps);
    for (c = lid; c < C; c += n) {
        float v = (x[c] - mean) * s;

        if (g)
            v = v * g[c] + bt[c];
        y[c] = apply_act(v, act, slope);
    }
}

/* Row-wise L2 normalisation of rows of C channels (token-major), as
 * torch F.normalize(x, dim=-1): y = x / max(||x||, eps); Y may alias X.
 * One work-group (a power of two up to 256, chosen by the host) per
 * row. */
__kernel void l2norm_rows(__global const float *X, __global float *Y,
                          const int C, const float eps)
{
    __local float scratch[256];
    const int lid = get_local_id(0), n = get_local_size(0);
    const long row = get_group_id(0);
    __global const float *x = X + row * C;
    __global float *y = Y + row * C;
    float s = 0.0f, inv;
    int c;

    for (c = lid; c < C; c += n)
        s += x[c] * x[c];
    s = wg_sum(s, scratch, n);
    /* rsqrt(max(s, eps^2)) = 1 / max(||x||, eps). */
    inv = rsqrt(fmax(s, eps * eps));
    for (c = lid; c < C; c += n)
        y[c] = x[c] * inv;
}

/* In-place softmax of rows of L entries scaled by scale (softmax(scale *
 * x), scale = 1 / temperature), one work-group (a power of two up to
 * 256, chosen by the host) per row. */
__kernel void softmax_rows(__global float *S, const int L, const float scale)
{
    __local float scratch[256];
    const int lid = get_local_id(0), n = get_local_size(0);
    __global float *s = S + (long)get_group_id(0) * L;
    float m = -INFINITY, sum = 0.0f, v;
    int j;

    for (j = lid; j < L; j += n)
        m = fmax(m, s[j] * scale);
    m = wg_max(m, scratch, n);
    for (j = lid; j < L; j += n) {
        v = exp(s[j] * scale - m);
        s[j] = v;
        sum += v;
    }
    v = 1.0f / wg_sum(sum, scratch, n);
    for (j = lid; j < L; j += n)
        s[j] *= v;
}

#define AB 16   /* Queries and keys per attention block. */
#define AMAXD 8 /* Head dimension per work-item column: d <= AB * AMAXD. */

/* Scaled dot-product attention by blocks (flash-attention style), never
 * storing the score matrix: O = softmax(scale * Q K^T) V per head, with
 * a running maximum and sum per query. Q, K, V and O are token-major
 * with head h at columns h * d .. h * d + d - 1 of rows of ldq/ldk/ldv/
 * ldo floats, from element offsets qoff..ooff; d <= 128. Work-group
 * 16 x 16 per (block of 16 queries, head): item (j, i) computes the
 * score of query i with key j of the current key block, then updates
 * the output columns j, j + 16, ... of query i. With kmask set, key k is
 * ignored where kmask[k] is 0 (a query with no key left gets zeros).
 * With causal set, query q only attends to keys k <= q (the text
 * tower); Q and K must then hold the same sequence positions. */
__kernel __attribute__((reqd_work_group_size(AB, AB, 1))) void
attention(__global const float *Q, const long qoff, const int ldq,
          __global const float *K, const long koff, const int ldk,
          __global const float *V, const long voff, const int ldv,
          __global float *O, const long ooff, const int ldo, const int Nq,
          const int Nk, const int d, const float scale,
          __global const uchar *kmask, const int causal)
{
    __local float qs[AB][AB * AMAXD + 1];
    __local float ks[AB][AB * AMAXD + 1];
    __local float vs[AB][AB * AMAXD + 1];
    __local float p[AB][AB + 1];
    __local float e[AB][AB + 1]; /* the row's exponentials, once each */
    const int j = get_local_id(0), i = get_local_id(1);
    const int q0 = get_group_id(1) * AB, h = get_group_id(2);
    const int qi = q0 + i;
    float o[AMAXD], m = -INFINITY, l = 0.0f;
    int t, c;

    Q += qoff + h * d;
    K += koff + h * d;
    V += voff + h * d;
    for (t = 0; t < AMAXD; t++)
        o[t] = 0.0f;
    for (c = j; c < d; c += AB)
        qs[i][c] = qi < Nq ? Q[(long)qi * ldq + c] * scale : 0.0f;

    for (int k0 = 0; k0 < Nk; k0 += AB) {
        float s = -INFINITY, mn, corr;

        /* Row i of the work-group loads key and value k0 + i. */
        for (c = j; c < d; c += AB) {
            const int kk = k0 + i;

            ks[i][c] = kk < Nk ? K[(long)kk * ldk + c] : 0.0f;
            vs[i][c] = kk < Nk ? V[(long)kk * ldv + c] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (k0 + j < Nk && (!kmask || kmask[k0 + j]) &&
            (!causal || k0 + j <= qi)) {
            s = 0.0f;
            for (c = 0; c < d; c++)
                s = mad(qs[i][c], ks[j][c], s);
        }
        p[i][j] = s;
        barrier(CLK_LOCAL_MEM_FENCE);

        /* Every item of row i sees the same scores: the same maximum. */
        mn = m;
        for (t = 0; t < AB; t++)
            mn = fmax(mn, p[i][t]);
        /* The whole row shares the same exponentials, so compute each
         * once: on a CPU exp() is a libm call, and doing it per output
         * column cost AB times as much (P9: attention was 3 GFLOP/s
         * against 105 for the GEMMs). Same values, same order. */
        e[i][j] = mn > -INFINITY ? exp(p[i][j] - mn) : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (mn > -INFINITY) {
            float sum = 0.0f;

            corr = exp(m - mn);
            for (t = 0; t < AMAXD; t++)
                o[t] *= corr;
            for (int kk = 0; kk < AB; kk++) {
                const float ev = e[i][kk];

                sum += ev;
                for (t = 0; t < AMAXD && j + AB * t < d; t++)
                    o[t] = mad(ev, vs[kk][j + AB * t], o[t]);
            }
            l = l * corr + sum;
            m = mn;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (qi < Nq)
        for (t = 0; t < AMAXD && j + AB * t < d; t++)
            O[ooff + (long)qi * ldo + h * d + j + AB * t] =
                l > 0.0f ? o[t] / l : 0.0f;
}

/* CPU variant of attention: one work-item per query row and head, no
 * local memory and no barriers. PoCL runs local-memory work-groups at
 * about 1 % of peak (the reason gemm_cpu_t / gemm_cpu_n exist): the
 * blocked kernel above spent its time on __local traffic and barriers
 * there (P9: 3 GFLOP/s against 105 for the GEMMs). The online softmax
 * is the same — keys in order, rescale on a new maximum — so results
 * differ from the blocked kernel only by rounding. d <= 128, enforced
 * by ops_attention. */
__kernel void attention_cpu(__global const float *Q, const long qoff,
                            const int ldq, __global const float *K,
                            const long koff, const int ldk,
                            __global const float *V, const long voff,
                            const int ldv, __global float *O, const long ooff,
                            const int ldo, const int Nq, const int Nk,
                            const int d, const float scale,
                            __global const uchar *kmask, const int causal)
{
    const int qi = get_global_id(0), h = get_global_id(1);
    float q[128], o[128];
    float m = -INFINITY, l = 0.0f;
    int c, k, kend;

    if (qi >= Nq)
        return;
    Q += qoff + h * d;
    K += koff + h * d;
    V += voff + h * d;
    for (c = 0; c < d; c++) {
        q[c] = Q[(long)qi * ldq + c] * scale;
        o[c] = 0.0f;
    }
    kend = causal && qi + 1 < Nk ? qi + 1 : Nk;
    for (k = 0; k < kend; k++) {
        float s = 0.0f, e, corr;

        if (kmask && !kmask[k])
            continue;
        for (c = 0; c < d; c++)
            s = mad(q[c], K[(long)k * ldk + c], s);
        if (s > m) {
            corr = exp(m - s); /* 0 on the first valid key */
            for (c = 0; c < d; c++)
                o[c] *= corr;
            l *= corr;
            m = s;
        }
        e = exp(s - m);
        l += e;
        for (c = 0; c < d; c++)
            o[c] = mad(e, V[(long)k * ldv + c], o[c]);
    }
    for (c = 0; c < d; c++)
        O[ooff + (long)qi * ldo + h * d + c] = l > 0.0f ? o[c] / l : 0.0f;
}

/* Local windows of a (C, H, W) tensor, as torch F.unfold: kh x kw
 * windows, stride, zero padding, into a (C * kh * kw, n) tensor, row
 * c * kh * kw + i * kw + j, column l - l0 for the n windows l = oy * Wo
 * + ox from l0 (im2col of a part of the output). With kh = kw = stride
 * and no padding this is the patchify of CLIP's patch-embed conv. */
__kernel void unfold(__global const float *in, const int C, const int H,
                     const int W, const int kh, const int kw, const int sy,
                     const int sx, const int py, const int px, const int Ho,
                     const int Wo, const int l0, const int n,
                     __global float *out)
{
    const int t = get_global_id(0), row = get_global_id(1), l = l0 + t;
    const int c = row / (kh * kw), i = (row / kw) % kh, j = row % kw;
    int iy, ix;

    if (t >= n || l >= Ho * Wo || row >= C * kh * kw)
        return;
    iy = (l / Wo) * sy - py + i;
    ix = (l % Wo) * sx - px + j;
    out[(size_t)row * n + t] = iy >= 0 && iy < H && ix >= 0 && ix < W
                                   ? in[((size_t)c * H + iy) * W + ix]
                                   : 0.0f;
}

/* Batched transpose: (B, R, C) to (B, C, R), 16 x 16 tiles through local
 * memory; channel-major (C, HW) to token-major (HW, C) and back. The
 * output starts at element out_off of each batch (the vision tower
 * transposes the patches to row 1, leaving row 0 for the class token). */
__kernel __attribute__((reqd_work_group_size(16, 16, 1))) void
transpose2d(__global const float *in, __global float *out, const int R,
            const int C, const long out_off)
{
    __local float t[16][17];
    const int b = get_global_id(2);
    const int c = get_global_id(0), r = get_global_id(1);
    const int lx = get_local_id(0), ly = get_local_id(1);
    const int c0 = get_group_id(0) * 16, r0 = get_group_id(1) * 16;
    const size_t base = (size_t)b * R * C;

    if (r < R && c < C)
        t[ly][lx] = in[base + (size_t)r * C + c];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (r0 + lx < R && c0 + ly < C)
        out[out_off + base + (size_t)(c0 + ly) * R + r0 + lx] = t[lx][ly];
}

/* Element-wise activation, in place or not. */
__kernel void act_map(__global const float *X, __global float *Y,
                      const int total, const int act, const float slope)
{
    const int i = get_global_id(0);

    if (i < total)
        Y[i] = apply_act(X[i], act, slope);
}

/* out[i] = alpha * a[i] + beta * b[i % bmod] (b NULL: alpha * a[i]);
 * out may alias a. Element-wise sums, scaling and broadcast biases. */
__kernel void axpby(__global float *out, __global const float *a,
                    const float alpha, __global const float *b,
                    const float beta, const int n, const int bmod)
{
    const int i = get_global_id(0);

    if (i >= n)
        return;
    out[i] = alpha * a[i] + (b ? beta * b[i % bmod] : 0.0f);
}

/* Row gather of an embedding table: out[r, c] = table[ids[r], c] for
 * r < rows, one work-item per (row, column). The text tower looks up
 * its token embeddings this way; ids is an int32 buffer. */
__kernel void embed_rows(__global const float *table,
                         __global const int *ids, __global float *out,
                         const int rows, const int C)
{
    const int r = get_global_id(0), c = get_global_id(1);

    if (r < rows && c < C)
        out[(size_t)r * C + c] = table[(size_t)ids[r] * C + c];
}

/* Random Fourier features of GeoCLIP's location encoder, as
 * rff.functional.gaussian_encoding: for n points v (row-major, 2
 * columns) and the stored frequency matrix b (E rows, 2 columns),
 * out[row, j] = cos(2 pi v.b[j]) and out[row, E + j] = sin(2 pi v.b[j])
 * for j < E, i.e. cat(cos(2 pi V B^T), sin(2 pi V B^T)). One
 * work-item per (point, frequency). */
__kernel void rff(__global const float *V, __global const float *B,
                  __global float *Out, const int n, const int E)
{
    const int j = get_global_id(0), row = get_global_id(1);
    const float TWO_PI = 6.283185307179586f;
    float vx, vy, bx, by, a;

    if (j >= E || row >= n)
        return;
    vx = V[2 * (long)row];
    vy = V[2 * (long)row + 1];
    bx = B[2 * j];
    by = B[2 * j + 1];
    a = TWO_PI * (vx * bx + vy * by);
    Out[(long)row * 2 * E + j] = cos(a);
    Out[(long)row * 2 * E + E + j] = sin(a);
}

#define TK_MAX 32 /* Largest k the topk kernel returns. */

/* Top-k of rows of S (row stride lds floats), as torch.topk: k values
 * per row in descending order and, for equal values, in ascending index
 * order. Vals and Idxs are (rows, k) row-major. One work-group of 256
 * per row: every item keeps the top TK_MAX of its strided chunk by
 * insertion (strictly greater, so among equal values the earlier index
 * survives), then k rounds merge the 256 sorted lists, each round taking
 * the best (value, then smallest index) across items. k must be in
 * 1..TK_MAX; n >= 1. */
__kernel __attribute__((reqd_work_group_size(256, 1, 1))) void
topk(__global const float *S, const long lds, __global float *Vals,
     __global int *Idxs, const int n, const int k, const int rows)
{
    __local float rv[256];
    __local int ri[256];
    const int lid = get_local_id(0);
    const int row = get_group_id(0);
    const __global float *s = S + row * lds;
    float kv[TK_MAX];
    int ki[TK_MAX], cnt = 0, head = 0, i, j, m, t;

    if (row >= rows)
        return;
    for (i = lid; i < n; i += 256) {
        const float v = s[i];

        for (j = 0; j < cnt; j++)
            if (kv[j] < v)
                break;
        if (j < cnt) {
            for (m = cnt - 1; m > j; m--) {
                kv[m] = kv[m - 1];
                ki[m] = ki[m - 1];
            }
            kv[j] = v;
            ki[j] = i;
            if (cnt < TK_MAX)
                cnt++;
        }
        else if (cnt < TK_MAX) {
            kv[cnt] = v;
            ki[cnt] = i;
            cnt++;
        }
        /* j == cnt == TK_MAX: v is not greater than anything kept. */
    }

    for (t = 0; t < k; t++) {
        float bv;
        int bi;

        rv[lid] = head < cnt ? kv[head] : -INFINITY;
        ri[lid] = head < cnt ? ki[head] : 0x7fffffff;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (j = 128; j > 0; j >>= 1) {
            if (lid < j) {
                const float ov = rv[lid + j];
                const int oi = ri[lid + j];

                if (ov > rv[lid] || (ov == rv[lid] && oi < ri[lid])) {
                    rv[lid] = ov;
                    ri[lid] = oi;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        bv = rv[0];
        bi = ri[0];
        if (lid == 0) {
            Vals[(long)row * k + t] = bv;
            Idxs[(long)row * k + t] = bi;
        }
        /* The winning item drops its head for the next round. */
        if (head < cnt && ki[head] == bi)
            head++;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

#endif /* CLIPCL_GEMM_ONLY */