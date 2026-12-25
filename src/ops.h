/* SPDX-License-Identifier: Unlicense
 * ops.h — host side of the generic tensor kernels (kernels.cl): kernel
 * handles, argument setting, launch geometry and the dispatch between
 * the generic, big, CPU-profile and half-weight GEMM kernels. The GEMM
 * and LayerNorm wrappers follow matching_opencl/src/ops.c, which in
 * turn follows i.sam3.opencl (same author, Unlicense).
 */
#ifndef CLIPCL_OPS_H
#define CLIPCL_OPS_H

#include "ocl_backend.h"

/* Activation codes: keep in sync with kernels.cl. */
#define CLIPCL_ACT_NONE 0
#define CLIPCL_ACT_GELU 1 /* Exact (erf) GELU. */
#define CLIPCL_ACT_RELU 2
#define CLIPCL_ACT_LEAKY 3 /* Negative slope passed as parameter. */
#define CLIPCL_ACT_GELU_TANH 4
#define CLIPCL_ACT_QGELU 5 /* quick_gelu: x * sigmoid(1.702 x). */

#define OPS_MAX_HEAD_DIM 128 /* attention kernel limit (AB * AMAXD;
                                attention_cpu's private arrays). */

/* One GEMM operand: a buffer, an element offset, a row stride and the
 * two batch strides (0 shares the operand across that batch axis). */
struct opnd {
    cl_mem buf;
    long off;
    int ld;
    long s0, s1;
};

struct ops {
    struct ocl_backend *ocl;
    cl_kernel gemm, gemm_big, gemm_cpu_t, gemm_cpu_n;
    cl_kernel gemm_h, gemm_big_h, gemm_cpu_t_h, gemm_cpu_n_h;
    cl_kernel layernorm, l2norm_rows, softmax_rows, attention, attention_cpu;
    cl_kernel unfold, transpose2d, act_map, axpby, embed_rows, rff, topk;
    cl_mem scratch; /* im2col buffer of ops_patch_embed. */
    size_t scratch_bytes;
};

void ops_init(struct ops *o, struct ocl_backend *ocl);
void ops_free(struct ops *o);
/* Drop the buffers grown on demand, after a failed call. */
void ops_reset(struct ops *o);

/* Launch and (with CLIPCL_PROFILE_KERNELS=1) time one kernel. */
void ops_run(struct ocl_backend *ocl, cl_kernel k, int dims, const size_t *g,
             const size_t *l, const char *what, double bytes, double flops);
void ops_report(void);

struct opnd ops_mat(cl_mem buf, long off, int ld);
struct opnd ops_bmat(cl_mem buf, long off, int ld, long s0, long s1);

/* C = act(alpha * A * op(B) + bias) + R, batched (nb batches split into
 * (nb / nb1, nb % nb1) with the given strides). See kernels.cl for the
 * full contract. */
void ops_gemm(struct ops *o, int M, int N, int K, struct opnd A, struct opnd B,
              int transb, struct opnd C, int nb, int nb1, cl_mem bias,
              int biasrow, cl_mem R, long roff, float alpha, int act,
              float slope);

/* Y (rows, out) = act(X (rows, in) * W (out, in)^T + b) [+ Y]: one
 * nn.Linear on tokens. */
void ops_linear(struct ops *o, int rows, int in, int out, cl_mem X, long xoff,
                cl_mem W, cl_mem b, cl_mem Y, long yoff, int act, float slope,
                int residual);

/* CLIP's patch-embed conv as unfold + GEMM: in (C, H, W), wt
 * (K, C * k * k), out (K, Ho * Wo) with Ho = (H - k) / s + 1 (H and W
 * must be divisible by the stride k, no padding: 224/14 and 336/14). */
void ops_patch_embed(struct ops *o, cl_mem in, int C, int H, int W, cl_mem wt,
                     int K, int k, int s, cl_mem out);

void ops_layernorm(struct ops *o, long rows, int C, cl_mem X, cl_mem Y,
                   cl_mem g, cl_mem b, float eps, int act, float slope);
void ops_l2norm_rows(struct ops *o, long rows, int C, cl_mem X, cl_mem Y,
                     float eps);
void ops_softmax_rows(struct ops *o, cl_mem S, long rows, int L, float scale);

/* Scaled dot-product attention per head; Q/K/V/O are operands into one
 * buffer each (the QKV of a block is one buffer at offsets 0, dim and
 * 2 * dim). causal != 0 restricts query q to keys k <= q. */
void ops_attention(struct ops *o, struct opnd Q, struct opnd K, struct opnd V,
                   struct opnd O, int Nq, int Nk, int nh, int d, float scale,
                   cl_mem kmask, int causal);

void ops_unfold(struct ops *o, cl_mem in, int C, int H, int W, int kh, int kw,
                int sy, int sx, int py, int px, int Ho, int Wo, int l0, int n,
                cl_mem out);
/* (b, R, C) -> (b, C, R); the output of each batch starts at out_off
 * elements into out (0 for the whole buffer). */
void ops_transpose2d(struct ops *o, cl_mem in, cl_mem out, int R, int C,
                     int batches, long out_off);
void ops_act(struct ops *o, cl_mem X, cl_mem Y, long n, int act, float slope);
void ops_axpby(struct ops *o, cl_mem out, cl_mem a, float alpha, cl_mem b,
               float beta, long n, int bmod);
/* Row gather: out (rows, C) with out[r] = the ids[r]-th row of table
 * (the token-embedding lookup; ids is an int32 buffer of rows). */
void ops_embed_rows(struct ops *o, cl_mem table, cl_mem ids, cl_mem out,
                    int rows, int C);

/* GeoCLIP's gaussian_encoding: V (n, 2) points, B (E, 2) stored
 * frequencies, Out (n, 2E) = cat(cos, sin)(2 pi V B^T). */
void ops_rff(struct ops *o, cl_mem V, cl_mem B, cl_mem Out, int n, int E);

/* torch.topk semantics: descending values, equal values in ascending
 * index order. Vals and Idxs are (rows, k); k in 1..32. */
void ops_topk(struct ops *o, cl_mem S, long lds, cl_mem Vals, cl_mem Idxs,
              int n, int k, int rows);

#endif /* CLIPCL_OPS_H */