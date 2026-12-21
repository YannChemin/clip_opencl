/* SPDX-License-Identifier: Unlicense
 * preprocess.h — PIL-exact CLIP image preprocessing (P3).
 *
 * The golden references (tests/ref/make_reference.py:pil_preprocess) are
 * PIL's: convert("RGB"), resize the shortest side to `size` with
 * Resampling.BICUBIC, centre crop, x/255, CLIP mean/std, HWC -> CHW.
 * clipcl_preprocess reproduces that pipeline bit-for-bit on the host;
 * image decoding itself stays on the command/test side (GDAL or stb).
 */
#ifndef CLIPCL_PREPROCESS_H
#define CLIPCL_PREPROCESS_H

#include <stddef.h>
#include <stdint.h>

/* Decoded image in memory: HWC, interleaved channels, row stride is
 * width * channels. channels == 4 behaves like PIL's convert("RGB"):
 * the alpha channel is dropped, not composited. */
struct clipcl_raw_image {
    int width;
    int height;
    int channels; /* 3 or 4 */
    const uint8_t *data;
};

/* CLIP preprocessing, PIL-exact: shortest side to `size` with PIL's
 * separable bicubic resampler (Pillow's 8-bit fixed-point path, filter
 * support scaled by the downscale factor), centre crop, x/255, CLIP
 * normalisation, HWC -> CHW. out holds 3 * size * size floats.
 * Returns 0 on success, -1 with err set on failure. */
int clipcl_preprocess(const struct clipcl_raw_image *img, int size, float *out,
                      char *err, size_t errsz);

#endif /* CLIPCL_PREPROCESS_H */