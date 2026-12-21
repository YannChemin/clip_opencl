/* SPDX-License-Identifier: Unlicense
 * preprocess.c — PIL-exact CLIP image preprocessing (P3).
 *
 * Faithful port of Pillow 11.1.0's 8-bit bicubic path
 * (src/libImaging/Resample.c: bicubic_filter, precompute_coeffs,
 * normalize_coeffs_8bpc, ImagingResampleHorizontal_8bpc,
 * ImagingResampleVertical_8bpc, ImagingResampleInner) plus the crop and
 * normalisation of tests/ref/make_reference.py:pil_preprocess.
 *
 * Bit-exactness notes:
 *  - coefficients are computed in double exactly as precompute_coeffs
 *    does (truncating (int) casts for the window bounds included), then
 *    quantised to 1/2^22 fixed point with round-half-away-from-zero
 *    (normalize_coeffs_8bpc);
 *  - the convolution accumulates in 64-bit ints from a 1 << 21 rounding
 *    bias and clamps with clip8 (floor of in >> 22, clamped to [0, 255]);
 *  - the horizontal pass rounds its output to uint8 before the vertical
 *    pass reads it, as Pillow's two-pass resize does;
 *  - RGBA input reads only the first three channels, matching
 *    convert("RGB") (alpha dropped, not composited);
 *  - Pillow resizes the whole shortest-side image and then crops; the
 *    crop is fused into the passes here. Every output row/column depends
 *    only on its own coefficients and source rows/columns, so the fused
 *    version is bit-identical and never materialises the full resize.
 *
 * The normalisation is float32 end to end, like numpy's NEP-50
 * float32-array / python-scalar arithmetic: u8 / 255.0f, then
 * (v - mean) / std with the float32 CLIP constants.
 */
#include "preprocess.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PRECISION_BITS 22
#define QUANT (1 << PRECISION_BITS) /* 4194304 */
#define ROUND_BIAS (1 << (PRECISION_BITS - 1))

/* Keeps the coefficient math exact in double and every allocation sane;
 * far beyond any real photo. */
#define CLIPCL_PRE_MAX_DIM (1 << 24)

static const float clipcl_mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
static const float clipcl_std[3] = {0.26862954f, 0.26130258f, 0.27577711f};

/* Pillow's bicubic_filter (Keys' a = -0.5), same expression order. */
static double bicubic_filter(double x)
{
    const double a = -0.5;
    if (x < 0.0) {
        x = -x;
    }
    if (x < 1.0) {
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    }
    if (x < 2.0) {
        return (((x - 5) * x + 8) * x - 4) * a;
    }
    return 0.0;
}

/* Pillow's clip8: the lookup table is 0 below index 0 and 255 above 255,
 * and in >> PRECISION_BITS floors for negative in (arithmetic shift).
 * floor division is written portably here. */
static int clip8(int64_t ss)
{
    int64_t q = ss / QUANT;
    if (ss < 0 && q * QUANT != ss) {
        q--;
    }
    if (q < 0) {
        return 0;
    }
    if (q > 255) {
        return 255;
    }
    return (int)q;
}

/* Per-axis filter windows, as precompute_coeffs + normalize_coeffs_8bpc:
 * for each requested output index xx in [out_lo, out_hi), the source
 * window [xmin, xmin + count) and its coefficients quantised to 1/2^22.
 * `outSize` is the full resized extent (scale depends on it) while the
 * arrays stay compact, indexed by xx - out_lo: coefficient computation
 * is per-index independent, so restricting the range to the crop window
 * cannot change any value. Returns ksize, or -1 with err set. */
static int precompute_axis(int inSize, int outSize, int out_lo, int out_hi,
                           int **boundsp, int32_t **kkp, char *err,
                           size_t errsz)
{
    int out = out_hi - out_lo;
    double scale = (double)inSize / (double)outSize;
    double filterscale = scale < 1.0 ? 1.0 : scale;
    double support = 2.0 * filterscale; /* bicubic support */
    int ksize = (int)ceil(support) * 2 + 1;
    int *bounds;
    double *prekk;
    int32_t *kk;
    int xx, x, i;

    if (outSize > INT_MAX / (ksize * (int)sizeof(double))) {
        snprintf(err, errsz, "preprocess: output extent too large");
        return -1;
    }
    bounds = malloc((size_t)out * 2 * sizeof(int));
    prekk = malloc((size_t)out * (size_t)ksize * sizeof(double));
    kk = malloc((size_t)out * (size_t)ksize * sizeof(int32_t));
    if (!bounds || !prekk || !kk) {
        snprintf(err, errsz, "preprocess: out of memory");
        free(bounds);
        free(prekk);
        free(kk);
        return -1;
    }

    for (xx = out_lo; xx < out_hi; xx++) {
        double center = (xx + 0.5) * scale;
        double ww = 0.0;
        double ss = 1.0 / filterscale;
        int xmin = (int)(center - support + 0.5); /* truncating, as Pillow */
        int xmax;
        double *k;
        if (xmin < 0) {
            xmin = 0;
        }
        xmax = (int)(center + support + 0.5);
        if (xmax > inSize) {
            xmax = inSize;
        }
        xmax -= xmin;
        k = &prekk[(size_t)(xx - out_lo) * (size_t)ksize];
        for (x = 0; x < xmax; x++) {
            double w = bicubic_filter((x + xmin - center + 0.5) * ss);
            k[x] = w;
            ww += w;
        }
        for (x = 0; x < xmax; x++) {
            if (ww != 0.0) {
                k[x] /= ww;
            }
        }
        for (; x < ksize; x++) {
            k[x] = 0;
        }
        bounds[(size_t)(xx - out_lo) * 2 + 0] = xmin;
        bounds[(size_t)(xx - out_lo) * 2 + 1] = xmax;
    }

    /* normalize_coeffs_8bpc: round half away from zero into 1/2^22. */
    for (i = 0; i < out * ksize; i++) {
        double v = prekk[i];
        kk[i] = (int32_t)(v < 0.0 ? -0.5 + v * (double)QUANT
                                  : 0.5 + v * (double)QUANT);
    }
    free(prekk);

    *boundsp = bounds;
    *kkp = kk;
    return ksize;
}

int clipcl_preprocess(const struct clipcl_raw_image *img, int size, float *out,
                      char *err, size_t errsz)
{
    int w, h, ch;
    int newW, newH, left, top;
    int need_h, need_v;
    int r0, r1;
    int ksize_h = 0, ksize_v = 0;
    int *bounds_h = NULL, *bounds_v = NULL;
    int32_t *kk_h = NULL, *kk_v = NULL;
    uint8_t *temp = NULL;
    int X, Y, x, y, c, r;

    if (!img || !img->data || !out) {
        snprintf(err, errsz, "preprocess: null argument");
        return -1;
    }
    w = img->width;
    h = img->height;
    ch = img->channels;
    if (size <= 0 || w <= 0 || h <= 0 || (ch != 3 && ch != 4)) {
        snprintf(err, errsz,
                 "preprocess: bad geometry (%dx%d, %d channels, size %d)", w, h,
                 ch, size);
        return -1;
    }

    /* Shortest side to `size` (pil_preprocess): int() truncates the
     * float64 ratio, as Python's int(h * size / w) does. */
    if (w < h) {
        newW = size;
        newH = (int)((double)h * size / (double)w);
    }
    else {
        newH = size;
        newW = (int)((double)w * size / (double)h);
    }
    if (newW > CLIPCL_PRE_MAX_DIM || newH > CLIPCL_PRE_MAX_DIM || newW < size ||
        newH < size) {
        snprintf(err, errsz, "preprocess: resized extent %dx%d out of range",
                 newW, newH);
        return -1;
    }
    left = (newW - size) / 2;
    top = (newH - size) / 2;

    /* Pillow's need_horizontal / need_vertical with the full-image box:
     * an axis whose extent is unchanged is a pure copy, no resampling. */
    need_h = (newW != w);
    need_v = (newH != h);

    /* Vertical windows for the crop rows only; the horizontal pass must
     * cover exactly the source rows those windows read. ymin is
     * non-decreasing in Y, so the union is one contiguous range. */
    if (need_v) {
        ksize_v = precompute_axis(h, newH, top, top + size, &bounds_v, &kk_v,
                                  err, errsz);
        if (ksize_v < 0) {
            return -1;
        }
        r0 = bounds_v[0];
        r1 = bounds_v[(size_t)(size - 1) * 2] +
             bounds_v[(size_t)(size - 1) * 2 + 1];
    }
    else {
        r0 = 0;
        r1 = h;
    }
    if (need_h) {
        ksize_h = precompute_axis(w, newW, left, left + size, &bounds_h, &kk_h,
                                  err, errsz);
        if (ksize_h < 0) {
            goto fail;
        }
    }

    /* Horizontal pass: source rows [r0, r1) -> temp, crop columns only,
     * output rounded to uint8 (ImagingResampleHorizontal_8bpc). */
    if (need_h) {
        temp = malloc((size_t)size * (size_t)(r1 - r0) * 3);
        if (!temp) {
            snprintf(err, errsz, "preprocess: out of memory");
            goto fail;
        }
        for (r = r0; r < r1; r++) {
            const uint8_t *srow =
                img->data + (size_t)r * (size_t)w * (size_t)ch;
            for (X = left; X < left + size; X++) {
                int xmin = bounds_h[(size_t)(X - left) * 2 + 0];
                int count = bounds_h[(size_t)(X - left) * 2 + 1];
                const int32_t *k = &kk_h[(size_t)(X - left) * (size_t)ksize_h];
                int64_t ss0 = ROUND_BIAS, ss1 = ROUND_BIAS, ss2 = ROUND_BIAS;
                uint8_t *dst;
                for (x = 0; x < count; x++) {
                    const uint8_t *px = srow + (size_t)(x + xmin) * (size_t)ch;
                    ss0 += (int64_t)px[0] * k[x];
                    ss1 += (int64_t)px[1] * k[x];
                    ss2 += (int64_t)px[2] * k[x];
                }
                dst =
                    temp +
                    ((size_t)(r - r0) * (size_t)size + (size_t)(X - left)) * 3;
                dst[0] = (uint8_t)clip8(ss0);
                dst[1] = (uint8_t)clip8(ss1);
                dst[2] = (uint8_t)clip8(ss2);
            }
        }
    }

    /* Vertical pass fused with crop, normalisation and CHW write
     * (ImagingResampleVertical_8bpc + pil_preprocess tail). Without a
     * vertical resample the rows pass through untouched, as Pillow's
     * copy does. */
    for (Y = top; Y < top + size; Y++) {
        int ymin = need_v ? bounds_v[(size_t)(Y - top) * 2 + 0] : Y;
        int count = need_v ? bounds_v[(size_t)(Y - top) * 2 + 1] : 1;
        const int32_t *ky =
            need_v ? &kk_v[(size_t)(Y - top) * (size_t)ksize_v] : NULL;
        for (X = left; X < left + size; X++) {
            int64_t ss0 = ROUND_BIAS, ss1 = ROUND_BIAS, ss2 = ROUND_BIAS;
            int t = X - left;
            if (need_v) {
                for (y = 0; y < count; y++) {
                    const uint8_t *px;
                    if (temp) {
                        px = temp + ((size_t)(ymin - r0 + y) * (size_t)size +
                                     (size_t)t) *
                                        3;
                    }
                    else {
                        px = img->data +
                             ((size_t)(ymin + y) * (size_t)w + (size_t)X) *
                                 (size_t)ch;
                    }
                    ss0 += (int64_t)px[0] * ky[y];
                    ss1 += (int64_t)px[1] * ky[y];
                    ss2 += (int64_t)px[2] * ky[y];
                }
            }
            for (c = 0; c < 3; c++) {
                int u8;
                float v;
                if (need_v) {
                    u8 = clip8(c == 0 ? ss0 : (c == 1 ? ss1 : ss2));
                }
                else {
                    const uint8_t *px;
                    if (temp) {
                        px = temp +
                             ((size_t)(Y - top) * (size_t)size + (size_t)t) * 3;
                    }
                    else {
                        px = img->data +
                             ((size_t)Y * (size_t)w + (size_t)X) * (size_t)ch;
                    }
                    u8 = px[c];
                }
                v = (float)u8 / 255.0f;
                out[(size_t)c * (size_t)size * (size_t)size +
                    (size_t)(Y - top) * (size_t)size + (size_t)t] =
                    (v - clipcl_mean[c]) / clipcl_std[c];
            }
        }
    }

    free(bounds_h);
    free(bounds_v);
    free(kk_h);
    free(kk_v);
    free(temp);
    return 0;

fail:
    free(bounds_h);
    free(bounds_v);
    free(kk_h);
    free(kk_v);
    free(temp);
    return -1;
}