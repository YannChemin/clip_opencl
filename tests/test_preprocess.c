/* SPDX-License-Identifier: Unlicense
 * test_preprocess.c — P3: PIL-exact preprocessing against the golden
 * dumps.
 *
 * Part 1 (always): the synthetic references of tests/ref/synth (see
 * make_synth.py), covering the paths the photos miss — upscaling with
 * the unscaled filter support, RGBA alpha drop, identity resize with
 * and without centre crop, odd scale ratios. Inputs are the saved
 * {name}_rgb.npy dumps, outputs compared bit-exactly against
 * {name}_pre.npy (the whole pipeline is integer + exact float32, so
 * PIL parity means memcmp equality).
 *
 * Part 2: the four P0 golden photos decoded with GDAL (the command-side
 * decoder; GDAL links the same system libjpeg-turbo/libpng16 as PIL,
 * verified byte-identical on the reference machine) and compared
 * bit-exactly against {name}_preprocessed.npy. Skipped with a note
 * when the source photos are absent (they live outside the repo).
 *
 * Part 3: argument validation.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <gdal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "npy.h"
#include "preprocess.h"
#include "test_util.h"

#ifndef CLIPCL_SRC_DIR
#define CLIPCL_SRC_DIR "."
#endif

#define SYNTH_DIR CLIPCL_SRC_DIR "/tests/ref/synth"
#define GOLDEN_DIR CLIPCL_SRC_DIR "/tests/ref/golden"

/* ---------------- bit-exact float comparison ---------------- */

static int cmp_f32_exact(const char *what, const float *got, const float *ref,
                         size_t n)
{
    size_t i, ndiff = 0, first = (size_t)-1;
    for (i = 0; i < n; i++) {
        if (memcmp(&got[i], &ref[i], sizeof(float)) != 0) {
            if (first == (size_t)-1) {
                first = i;
            }
            ndiff++;
        }
    }
    if (ndiff) {
        fprintf(stderr,
                "FAIL %s: %zu/%zu floats differ, first at %zu: got %.9g, ref "
                "%.9g\n",
                what, ndiff, n, first, (double)got[first], (double)ref[first]);
        return 1;
    }
    return 0;
}

/* ---------------- part 1: synthetic references ---------------- */

struct synth_case {
    const char *name;
};

static const struct synth_case synth_cases[] = {
    {"up_rgba"},  {"tall"},        {"wide_id_crop"},
    {"identity"}, {"odd_333x222"}, {"down_512x384"},
};

static int run_synth(void)
{
    char path_rgb[512], path_pre[512], msg[256];
    size_t i;

    for (i = 0; i < sizeof(synth_cases) / sizeof(synth_cases[0]); i++) {
        struct npy_array rgb, pre;
        struct clipcl_raw_image img;
        float *out;
        const char *name = synth_cases[i].name;
        int fails_before = clipcl_test_fails;

        snprintf(path_rgb, sizeof(path_rgb), SYNTH_DIR "/%s_rgb.npy", name);
        snprintf(path_pre, sizeof(path_pre), SYNTH_DIR "/%s_pre.npy", name);
        if (npy_load(path_rgb, &rgb, msg, sizeof(msg)) != 0) {
            fprintf(stderr, "FAIL synth %s: %s\n", name, msg);
            clipcl_test_fails++;
            continue;
        }
        if (npy_load(path_pre, &pre, msg, sizeof(msg)) != 0) {
            fprintf(stderr, "FAIL synth %s: %s\n", name, msg);
            npy_free(&rgb);
            clipcl_test_fails++;
            continue;
        }
        CHECK_MSG(pre.is_f32 && pre.ndim == 3 && pre.shape[0] == 3 &&
                      pre.shape[1] == 224 && pre.shape[2] == 224,
                  "synth %s: bad reference shape", name);
        CHECK_MSG(rgb.ndim == 3 && (rgb.shape[2] == 3 || rgb.shape[2] == 4),
                  "synth %s: bad input shape", name);
        if (clipcl_test_fails != fails_before) {
            npy_free(&rgb);
            npy_free(&pre);
            continue;
        }

        img.width = rgb.shape[1];
        img.height = rgb.shape[0];
        img.channels = rgb.shape[2];
        img.data = rgb.data;
        out = malloc(3 * 224 * 224 * sizeof(float));
        CHECK_MSG(out != NULL, "synth %s: out of memory", name);
        if (out && clipcl_preprocess(&img, 224, out, msg, sizeof(msg)) != 0) {
            fprintf(stderr, "FAIL synth %s: %s\n", name, msg);
            clipcl_test_fails++;
        }
        else if (out) {
            char what[128];
            snprintf(what, sizeof(what), "synth %s", name);
            clipcl_test_fails +=
                cmp_f32_exact(what, out, pre.data, 3 * 224 * 224);
        }
        free(out);
        npy_free(&rgb);
        npy_free(&pre);
    }
    return clipcl_test_fails;
}

/* ---------------- part 2: golden photos via GDAL ---------------- */

/* Decode path with GDAL into HWC uint8 (alpha kept when present: the
 * library must drop it like PIL's convert("RGB")). Returns 0 on
 * success, -1 with msg set. */
static int gdal_decode(const char *path, struct npy_array *a, char *msg,
                       size_t msgsz)
{
    GDALDatasetH ds;
    int w, h, nb, b;
    uint8_t *hwc;

    ds = GDALOpenEx(path, GDAL_OF_RASTER, NULL, NULL, NULL);
    if (!ds) {
        snprintf(msg, msgsz, "GDAL cannot open %s", path);
        return -1;
    }
    w = GDALGetRasterXSize(ds);
    h = GDALGetRasterYSize(ds);
    nb = GDALGetRasterCount(ds);
    if (w <= 0 || h <= 0 || nb < 3 || nb > 4) {
        snprintf(msg, msgsz, "%s: unexpected geometry %dx%d bands %d", path, w,
                 h, nb);
        GDALClose(ds);
        return -1;
    }
    hwc = calloc((size_t)w * h * nb, 1);
    if (!hwc) {
        GDALClose(ds);
        snprintf(msg, msgsz, "out of memory");
        return -1;
    }
    for (b = 0; b < nb; b++) {
        unsigned char *band = malloc((size_t)w * h);
        CPLErr err;
        int x, y;
        if (!band) {
            free(hwc);
            GDALClose(ds);
            snprintf(msg, msgsz, "out of memory");
            return -1;
        }
        err = GDALRasterIO(GDALGetRasterBand(ds, b + 1), GF_Read, 0, 0, w, h,
                           band, w, h, GDT_Byte, 0, 0);
        if (err == CE_Failure) {
            free(band);
            free(hwc);
            GDALClose(ds);
            snprintf(msg, msgsz, "GDALRasterIO failed on %s band %d", path,
                     b + 1);
            return -1;
        }
        for (y = 0; y < h; y++) {
            for (x = 0; x < w; x++) {
                hwc[((size_t)y * w + x) * nb + b] = band[(size_t)y * w + x];
            }
        }
        free(band);
    }
    GDALClose(ds);

    a->data = hwc;
    a->is_f32 = 0;
    a->ndim = 3;
    a->shape[0] = h;
    a->shape[1] = w;
    a->shape[2] = nb;
    a->nelem = (size_t)w * h * nb;
    return 0;
}

struct golden_img {
    const char *name;
    const char *path;
};

static const struct golden_img golden_imgs[] = {
    {"kauai", "/home/yann/dev/geo-clip/geoclip/images/Kauai.png"},
    {"thinkgeo_7406", "/home/yann/RSDATA/benchmarks/ThinkGeo/image/7406.jpg"},
    {"thinkgeo_40115", "/home/yann/RSDATA/benchmarks/ThinkGeo/image/40115.jpg"},
    {"tanager_kanpur", "/home/yann/RSDATA/STAC/Tanager_Kanpur/thumbnails/"
                       "20250321_054913_Tanager_Kanpur.jpg"},
};

static int run_golden(void)
{
    char path_pre[512], msg[256];
    size_t i;
    int ran = 0;

    GDALAllRegister();
    for (i = 0; i < sizeof(golden_imgs) / sizeof(golden_imgs[0]); i++) {
        struct npy_array raw, pre;
        struct clipcl_raw_image img;
        float *out;
        const char *name = golden_imgs[i].name;

        if (access(golden_imgs[i].path, R_OK) != 0) {
            continue; /* photos live outside the repo; skip the section */
        }
        if (gdal_decode(golden_imgs[i].path, &raw, msg, sizeof(msg)) != 0) {
            fprintf(stderr, "FAIL golden %s: %s\n", name, msg);
            clipcl_test_fails++;
            continue;
        }
        snprintf(path_pre, sizeof(path_pre), GOLDEN_DIR "/%s_preprocessed.npy",
                 name);
        if (npy_load(path_pre, &pre, msg, sizeof(msg)) != 0) {
            fprintf(stderr, "FAIL golden %s: %s\n", name, msg);
            npy_free(&raw);
            clipcl_test_fails++;
            continue;
        }
        img.width = raw.shape[1];
        img.height = raw.shape[0];
        img.channels = raw.shape[2];
        img.data = raw.data;
        out = malloc(3 * 224 * 224 * sizeof(float));
        CHECK_MSG(out != NULL, "golden %s: out of memory", name);
        if (out && clipcl_preprocess(&img, 224, out, msg, sizeof(msg)) != 0) {
            fprintf(stderr, "FAIL golden %s: %s\n", name, msg);
            clipcl_test_fails++;
        }
        else if (out) {
            char what[128];
            snprintf(what, sizeof(what), "golden %s", name);
            clipcl_test_fails +=
                cmp_f32_exact(what, out, pre.data, 3 * 224 * 224);
        }
        free(out);
        npy_free(&raw);
        npy_free(&pre);
        ran++;
    }
    if (!ran) {
        printf("golden photos not present, part 2 skipped\n");
    }
    return clipcl_test_fails;
}

/* ---------------- part 3: validation ---------------- */

static void run_validation(void)
{
    struct clipcl_raw_image img;
    uint8_t px[3 * 4 * 3];
    float out[3 * 4 * 4];
    char msg[256];
    size_t i;

    img.width = 4;
    img.height = 4;
    img.channels = 3;
    img.data = px;
    for (i = 0; i < sizeof(px); i++) {
        px[i] = (uint8_t)(i * 7);
    }
    CHECK_MSG(clipcl_preprocess(&img, 4, out, msg, sizeof(msg)) == 0,
              "validation: small image should work");

    CHECK_MSG(clipcl_preprocess(NULL, 224, out, msg, sizeof(msg)) != 0,
              "validation: null image rejected");
    CHECK_MSG(clipcl_preprocess(&img, 0, out, msg, sizeof(msg)) != 0,
              "validation: zero size rejected");
    img.channels = 2;
    CHECK_MSG(clipcl_preprocess(&img, 4, out, msg, sizeof(msg)) != 0,
              "validation: 2 channels rejected");
    img.channels = 3;
    img.width = 0;
    CHECK_MSG(clipcl_preprocess(&img, 4, out, msg, sizeof(msg)) != 0,
              "validation: zero width rejected");
    img.width = 4;
}

int main(void)
{
    run_synth();
    run_golden();
    run_validation();
    return clipcl_test_done("test_preprocess");
}