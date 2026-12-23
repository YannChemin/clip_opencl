/* SPDX-License-Identifier: Unlicense
 * test_geoclip.c — P6: the GeoCLIP heads.
 *
 * Against the P0 goldens and the derived top-5 arrays:
 *  - the location encoder on the first 1000 gallery points: raw
 *    features relative L2 <= 5e-4 (the reference's float32 Equal
 *    Earth projection differs from this port's double one by ~3 ULP,
 *    amplified by the sigma=256 capsule; see the check below) and
 *    normalised cosine >= 0.9999;
 *  - the image head on the four golden CLIP embeddings: relative L2 <=
 *    1e-4 (and cosine >= 0.999 with fp16 weights);
 *  - the gallery cache round-trip (write, read back, identical);
 *  - the full 100 000-point gallery and the geolocation: top-5 indices
 *    identical in order and probabilities within 1e-3 (TODO section 6).
 * Skips (exit 77) without the weights, the gallery CSV or the goldens.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "geoclip.h"
#include "npy.h"
#include "test_util.h"

#ifndef CLIPCL_SRC_DIR
#define CLIPCL_SRC_DIR "."
#endif
#define GOLDEN_DIR CLIPCL_SRC_DIR "/tests/ref/golden"
#define SYNTH_DIR CLIPCL_SRC_DIR "/tests/ref/synth"

/* The four golden photos, in the order of meta.json's "images" (the
 * order of tests/ref/synth/geoclip_top5_*.npy). */
static const char *images[] = {"kauai", "thinkgeo_7406", "thinkgeo_40115",
                               "tanager_kanpur"};
#define NIMAGES ((int)(sizeof(images) / sizeof(images[0])))
#define NGALLERY 100000
#define TOPK 5

/* Read a "LAT,LON" CSV (header line) into coords (n, 2); at most max
 * rows. Returns the row count, or -1 with err. */
static int load_csv(const char *path, float *coords, int max, char *err,
                    size_t errsz)
{
    FILE *f = fopen(path, "rb");
    char line[128];
    int n = 0;

    if (!f) {
        snprintf(err, errsz, "geoclip test: cannot open <%s>", path);
        return -1;
    }
    if (!fgets(line, sizeof(line), f)) { /* header */
        fclose(f);
        snprintf(err, errsz, "geoclip test: <%s> is empty", path);
        return -1;
    }
    while (n < max && fgets(line, sizeof(line), f)) {
        float lat, lon;

        if (sscanf(line, "%f,%f", &lat, &lon) != 2)
            continue;
        coords[2 * n] = lat;
        coords[2 * n + 1] = lon;
        n++;
    }
    fclose(f);
    return n;
}

/* L2-normalise n floats in place (the test's F.normalize). */
static void norm_in_place(float *x, int n)
{
    double s = 0.0;
    int i;

    for (i = 0; i < n; i++)
        s += (double)x[i] * x[i];
    s = 1.0 / sqrt(s > 1e-24 ? s : 1e-24);
    for (i = 0; i < n; i++)
        x[i] = (float)(x[i] * s);
}

int main(void)
{
    char root[512], mlp_path[768], loc_path[768], logit_path[768],
        csv_path[768];
    char path[768], err[512], msg[1024];
    struct clipcl_geoclip *g, *gh;
    struct ocl_backend ocl, ocl_h;
    struct ops ops, opsh;
    struct npy_array coords1000, locfeat, locfeat_n, top5_idx, top5_prob;
    const char *why = NULL;
    float *coords = NULL, *feat, *got;
    cl_mem gallery;
    int i, j, n, cache_rc = -1;
    double worst_p = 0.0;

    clipcl_test_models(root, sizeof(root));
    snprintf(mlp_path, sizeof(mlp_path),
             "%s/geoclip/image_encoder_mlp_weights.pth", root);
    snprintf(loc_path, sizeof(loc_path),
             "%s/geoclip/location_encoder_weights.pth", root);
    snprintf(logit_path, sizeof(logit_path),
             "%s/geoclip/logit_scale_weights.pth", root);
    snprintf(csv_path, sizeof(csv_path), "%s/geoclip/coordinates_100K.csv",
             root);
    if (!clipcl_test_fexists(mlp_path) || !clipcl_test_fexists(loc_path) ||
        !clipcl_test_fexists(logit_path) || !clipcl_test_fexists(csv_path))
        TEST_SKIP("geoclip weights or gallery CSV missing");
    snprintf(path, sizeof(path), GOLDEN_DIR "/gallery_coords_first1000.npy");
    if (!clipcl_test_fexists(path))
        TEST_SKIP("golden gallery coords missing");
    snprintf(path, sizeof(path), SYNTH_DIR "/geoclip_top5_idx.npy");
    if (!clipcl_test_fexists(path))
        TEST_SKIP("synthetic geoclip top5 goldens missing");

    if (ocl_init(&ocl, clipcl_test_device(), -1, 0, &why, err, sizeof err) != 0)
        TEST_SKIP(err);
    printf("device: %s [%s], profile %s (%s)\n", ocl.device_name,
           ocl.platform_name, ocl_arch_name(ocl.arch), why);
    ops_init(&ops, &ocl);
    g = clipcl_geoclip_load(&ops, mlp_path, loc_path, logit_path, msg,
                            sizeof msg);
    if (!g) {
        fprintf(stderr, "FAIL: %s\n", msg);
        return 1;
    }

    /* --- The location encoder on the first 1000 gallery points. --- */
    snprintf(path, sizeof(path), GOLDEN_DIR "/gallery_coords_first1000.npy");
    if (npy_load(path, &coords1000, msg, sizeof msg) != 0) {
        fprintf(stderr, "FAIL: %s\n", msg);
        return 1;
    }
    snprintf(path, sizeof(path), GOLDEN_DIR "/location_features_1000.npy");
    if (npy_load(path, &locfeat, msg, sizeof msg) != 0) {
        fprintf(stderr, "FAIL: %s\n", msg);
        return 1;
    }
    snprintf(path, sizeof(path), GOLDEN_DIR "/location_features_1000_norm.npy");
    if (npy_load(path, &locfeat_n, msg, sizeof msg) != 0) {
        fprintf(stderr, "FAIL: %s\n", msg);
        return 1;
    }
    if (!coords1000.is_f32 || coords1000.ndim != 2 ||
        coords1000.shape[0] != 1000 || coords1000.shape[1] != 2 ||
        !locfeat.is_f32 || locfeat.ndim != 2 || locfeat.shape[0] != 1000 ||
        locfeat.shape[1] != CLIPCL_GEO_DIM) {
        fprintf(stderr, "FAIL: unexpected location-feature shapes\n");
        return 1;
    }
    got = malloc((size_t)1000 * CLIPCL_GEO_DIM * sizeof(float));
    if (clipcl_geoclip_locenc(g, coords1000.data, 1000, got, msg, sizeof msg) !=
        0) {
        fprintf(stderr, "FAIL locenc: %s\n", msg);
        return 1;
    }
    {
        double r = clipcl_test_rel_l2(got, locfeat.data,
                                      (size_t)1000 * CLIPCL_GEO_DIM);
        float *gn = malloc((size_t)1000 * CLIPCL_GEO_DIM * sizeof(float));
        double c;

        memcpy(gn, got, (size_t)1000 * CLIPCL_GEO_DIM * sizeof(float));
        for (i = 0; i < 1000; i++)
            norm_in_place(gn + (size_t)i * CLIPCL_GEO_DIM, CLIPCL_GEO_DIM);
        c = clipcl_test_cosine(gn, locfeat_n.data,
                               (size_t)1000 * CLIPCL_GEO_DIM);
        /* The raw-feature tolerance is 5e-4, not the usual 1e-4: the
         * reference computes the Equal Earth projection in torch
         * float32 (its vectorised sin/cos/asin differ from glibc by
         * ~1 ULP per op), this port projects in double and rounds
         * once; the ~3 ULP coordinate difference is amplified by the
         * sigma=256 capsule (|b| up to 1022) into a ~1.8e-4 feature
         * difference. A float32 host projection measures no better
         * (1.8e-4), so the difference is the reference's own
         * float32 EE, not this chain: the rff and GEMM kernels are
         * checked to 1e-5 in test_kernels, the normalised features
         * below and the top-5 geolocation are the acceptance
         * criteria (TODO section 6). */
        CHECK_MSG(r <= 5e-4, "location features: relative L2 %.3e > 5e-4", r);
        CHECK_MSG(c >= 0.9999, "location features (norm): cosine %.6f < 0.9999",
                  c);
        printf("  locenc(1000): relative L2 %.3e, norm cosine %.6f\n", r, c);
        free(gn);
    }
    free(got);
    npy_free(&coords1000);
    npy_free(&locfeat);
    npy_free(&locfeat_n);

    /* --- The image head on the four golden embeddings. --- */
    feat = malloc(CLIPCL_GEO_DIM * sizeof(float));
    for (i = 0; i < NIMAGES; i++) {
        struct npy_array e, f;
        double r;

        snprintf(path, sizeof(path), GOLDEN_DIR "/%s_image_embedding.npy",
                 images[i]);
        if (npy_load(path, &e, msg, sizeof msg) != 0) {
            fprintf(stderr, "FAIL: %s\n", msg);
            return 1;
        }
        snprintf(path, sizeof(path), GOLDEN_DIR "/%s_geoclip_image_feat.npy",
                 images[i]);
        if (npy_load(path, &f, msg, sizeof msg) != 0) {
            fprintf(stderr, "FAIL: %s\n", msg);
            return 1;
        }
        if (!e.is_f32 || e.nelem != CLIPCL_GEO_MLP || !f.is_f32 ||
            f.nelem != CLIPCL_GEO_DIM) {
            fprintf(stderr, "FAIL: unexpected %s feature shapes\n", images[i]);
            return 1;
        }
        if (clipcl_geoclip_image_head(g, e.data, feat, msg, sizeof msg) != 0) {
            fprintf(stderr, "FAIL image head %s: %s\n", images[i], msg);
            return 1;
        }
        r = clipcl_test_rel_l2(feat, f.data, CLIPCL_GEO_DIM);
        CHECK_MSG(r <= 1e-4, "%s image head: relative L2 %.3e > 1e-4",
                  images[i], r);
        npy_free(&e);
        npy_free(&f);
    }
    printf("  image head: 4 embeddings, relative L2 <= 1e-4\n");

    /* --- The gallery cache round-trip (100 points). --- */
    {
        char cache[256];
        struct npy_array c100;
        float *c = malloc(2 * 100 * sizeof(float));
        float *b1 = malloc((size_t)100 * CLIPCL_GEO_DIM * sizeof(float));
        float *b2 = malloc((size_t)100 * CLIPCL_GEO_DIM * sizeof(float));
        cl_mem g1, g2;
        FILE *probe;

        if (!clipcl_test_tmp("gallery-cache.bin", cache, sizeof cache))
            TEST_SKIP("no scratch path for the gallery cache");
        probe = fopen(cache, "wb");
        if (probe)
            fclose(probe);
        remove(cache);
        if (!probe)
            printf("  note: cache dir not writable, skipping the cache test\n");
        else {
            /* The first 100 coordinates from the golden file. */
            snprintf(path, sizeof(path),
                     GOLDEN_DIR "/gallery_coords_first1000.npy");
            if (npy_load(path, &c100, msg, sizeof msg) != 0) {
                fprintf(stderr, "FAIL: %s\n", msg);
                return 1;
            }
            memcpy(c, c100.data, 2 * 100 * sizeof(float));
            npy_free(&c100);
            g1 = clipcl_geoclip_gallery(g, c, 100, cache, msg, sizeof msg);
            g2 = clipcl_geoclip_gallery(g, c, 100, cache, msg, sizeof msg);
            if (!g1 || !g2) {
                fprintf(stderr, "FAIL gallery cache: %s\n", msg);
                return 1;
            }
            ocl_read(clipcl_geoclip_ocl(g), g1, 0, b1,
                     (size_t)100 * CLIPCL_GEO_DIM * sizeof(float));
            ocl_read(clipcl_geoclip_ocl(g), g2, 0, b2,
                     (size_t)100 * CLIPCL_GEO_DIM * sizeof(float));
            cache_rc =
                memcmp(b1, b2, (size_t)100 * CLIPCL_GEO_DIM * sizeof(float)) ==
                0;
            CHECK(cache_rc);
            printf("  gallery cache: write + read-back %s\n",
                   cache_rc ? "identical" : "DIFFER");
            ocl_release(clipcl_geoclip_ocl(g), &g1);
            ocl_release(clipcl_geoclip_ocl(g), &g2);
            remove(cache);
        }
        free(c);
        free(b1);
        free(b2);
    }

    /* --- The full gallery and the geolocation. --- */
    coords = malloc((size_t)NGALLERY * 2 * sizeof(float));
    n = load_csv(csv_path, coords, NGALLERY, msg, sizeof msg);
    if (n != NGALLERY) {
        fprintf(stderr, "FAIL: <%s> has %d rows, expected %d\n", csv_path, n,
                NGALLERY);
        return 1;
    }
    if (npy_load(SYNTH_DIR "/geoclip_top5_idx.npy", &top5_idx, msg,
                 sizeof msg) != 0 ||
        npy_load(SYNTH_DIR "/geoclip_top5_prob.npy", &top5_prob, msg,
                 sizeof msg) != 0) {
        fprintf(stderr, "FAIL: %s\n", msg);
        return 1;
    }
    if (!top5_idx.is_i8 || top5_idx.ndim != 2 || top5_idx.shape[0] != NIMAGES ||
        top5_idx.shape[1] != TOPK || !top5_prob.is_f32 || top5_prob.ndim != 2 ||
        top5_prob.shape[0] != NIMAGES || top5_prob.shape[1] != TOPK) {
        fprintf(stderr, "FAIL: unexpected top5 golden shapes\n");
        return 1;
    }
    printf("building the %d-point gallery ...\n", NGALLERY);
    gallery =
        clipcl_geoclip_gallery(g, coords, NGALLERY, NULL, msg, sizeof msg);
    if (!gallery) {
        fprintf(stderr, "FAIL gallery: %s\n", msg);
        return 1;
    }
    for (i = 0; i < NIMAGES; i++) {
        int idxs[TOPK];
        float probs[TOPK];
        const int64_t *gidx = (const int64_t *)top5_idx.data + (size_t)i * TOPK;
        const float *gprob = (const float *)top5_prob.data + (size_t)i * TOPK;
        int bad = 0;
        double dp = 0.0;

        snprintf(path, sizeof(path), GOLDEN_DIR "/%s_geoclip_image_feat.npy",
                 images[i]);
        /* Re-run the image head so the geolocation uses this chain's
         * own feature (the head was checked above). */
        {
            struct npy_array e;

            snprintf(path, sizeof(path), GOLDEN_DIR "/%s_image_embedding.npy",
                     images[i]);
            if (npy_load(path, &e, msg, sizeof msg) != 0) {
                fprintf(stderr, "FAIL: %s\n", msg);
                return 1;
            }
            clipcl_geoclip_image_head(g, e.data, feat, msg, sizeof msg);
            npy_free(&e);
        }
        if (clipcl_geoclip_predict(g, feat, gallery, NGALLERY, TOPK, idxs,
                                   probs, msg, sizeof msg) != 0) {
            fprintf(stderr, "FAIL predict %s: %s\n", images[i], msg);
            return 1;
        }
        for (j = 0; j < TOPK; j++) {
            if (idxs[j] != (int)gidx[j])
                bad++;
            dp = fabs((double)probs[j] - (double)gprob[j]);
            if (dp > worst_p)
                worst_p = dp;
        }
        CHECK_MSG(bad == 0,
                  "%s: %d of %d top-5 indices differ (got %d,%d,%d,%d,%d; "
                  "want %d,%d,%d,%d,%d)",
                  images[i], bad, TOPK, idxs[0], idxs[1], idxs[2], idxs[3],
                  idxs[4], (int)gidx[0], (int)gidx[1], (int)gidx[2],
                  (int)gidx[3], (int)gidx[4]);
        printf("  %s: top5 %s, max |dp| %.2e\n", images[i],
               bad ? "MISMATCH" : "identical", dp);
    }
    CHECK_MSG(worst_p <= 1e-3, "top-5 probabilities: max |dp| %.3e > 1e-3",
              worst_p);

    ocl_release(clipcl_geoclip_ocl(g), &gallery);
    clipcl_geoclip_free(g);
    ops_free(&ops);
    ocl_free(&ocl);
    free(coords);

    /* --- fp16 weights: the image head must stay close. --- */
    if (ocl_init(&ocl_h, clipcl_test_device(), -1, 1, &why, err, sizeof err) ==
        0) {
        double cmin = 1.0;

        printf("fp16-weight device: %s [%s]\n", ocl_h.device_name,
               ocl_h.platform_name);
        ops_init(&opsh, &ocl_h);
        gh = clipcl_geoclip_load(&opsh, mlp_path, loc_path, logit_path, msg,
                                 sizeof msg);
        if (!gh) {
            fprintf(stderr, "FAIL fp16: %s\n", msg);
            return 1;
        }
        for (i = 0; i < NIMAGES; i++) {
            struct npy_array e, f;
            double c;

            snprintf(path, sizeof(path), GOLDEN_DIR "/%s_image_embedding.npy",
                     images[i]);
            npy_load(path, &e, msg, sizeof msg);
            snprintf(path, sizeof(path),
                     GOLDEN_DIR "/%s_geoclip_image_feat.npy", images[i]);
            npy_load(path, &f, msg, sizeof msg);
            clipcl_geoclip_image_head(gh, e.data, feat, msg, sizeof msg);
            c = clipcl_test_cosine(feat, f.data, CLIPCL_GEO_DIM);
            if (c < cmin)
                cmin = c;
            npy_free(&e);
            npy_free(&f);
        }
        CHECK_MSG(cmin >= 0.999, "fp16 image head: worst cosine %.6f < 0.999",
                  cmin);
        printf("  fp16 image head: worst cosine %.6f\n", cmin);
        clipcl_geoclip_free(gh);
        ops_free(&opsh);
        ocl_free(&ocl_h);
    }
    else
        printf("note: fp16-weight program unavailable (%s)\n", err);
    free(feat);

    if (getenv("CLIPCL_PROFILE_KERNELS") && *getenv("CLIPCL_PROFILE_KERNELS") &&
        strcmp(getenv("CLIPCL_PROFILE_KERNELS"), "0") != 0)
        ops_report();
    return clipcl_test_done("test_geoclip");
}