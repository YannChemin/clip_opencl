/* SPDX-License-Identifier: Unlicense
 * test_vision.c — P4: the vision tower against the P0 golden dumps.
 *
 * The preprocessed inputs are the golden {name}_preprocessed.npy (no
 * decoder needed: P3 already proved those bit-exact). Each of the four
 * photos runs the whole tower and compares, against the goldens:
 *  - the outputs of blocks 0, 11 and 23 (after both residuals),
 *    relative L2 <= 1e-4 (TODO section 6);
 *  - the 768-float embedding, cosine >= 0.9999.
 * Then the same with precision=fp16 (weights stored as half): the
 * embedding cosine >= 0.999 is the spec'd tolerance for that path.
 * Skips (exit 77) without the weights or an OpenCL device.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "npy.h"
#include "ops.h"
#include "test_util.h"
#include "vision.h"

#ifndef CLIPCL_SRC_DIR
#define CLIPCL_SRC_DIR "."
#endif
#define GOLDEN_DIR CLIPCL_SRC_DIR "/tests/ref/golden"

static const char *images[] = {"kauai", "thinkgeo_7406", "thinkgeo_40115",
                               "tanager_kanpur"};
#define NIMAGES ((int)(sizeof(images) / sizeof(images[0])))

static const int cap_blocks[] = {0, 11, 23};
#define NCAP ((int)(sizeof(cap_blocks) / sizeof(cap_blocks[0])))

/* relative L2 of got against ref, over n floats */
static double rel_l2(const float *got, const float *ref, size_t n)
{
    double num = 0.0, den = 0.0;
    size_t i;

    for (i = 0; i < n; i++) {
        double d = (double)got[i] - (double)ref[i];

        num += d * d;
        den += (double)ref[i] * (double)ref[i];
    }
    if (den == 0.0)
        return num > 0.0 ? INFINITY : 0.0;
    return sqrt(num / den);
}

static double cosine(const float *a, const float *b, size_t n)
{
    double dot = 0.0, na = 0.0, nb = 0.0;
    size_t i;

    for (i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    if (na == 0.0 || nb == 0.0)
        return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

/* One photo: the tower on the golden preprocessed input, blocks and
 * embedding against the goldens. block_tol <= 0 skips the block
 * comparison (the fp16 path only spec's the embedding). */
static int check_image(struct clipcl_vision *v, const char *name,
                       double block_tol, double cos_tol)
{
    char path[512], msg[256];
    struct npy_array pre, emb_ref;
    struct npy_array cap_ref[NCAP];
    float *got[NCAP], *embed;
    cl_mem img;
    int i, fails_before = clipcl_test_fails;
    int ok = 1;

    memset(got, 0, sizeof(got));
    embed = NULL;
    snprintf(path, sizeof(path), GOLDEN_DIR "/%s_preprocessed.npy", name);
    if (npy_load(path, &pre, msg, sizeof(msg)) != 0) {
        fprintf(stderr, "FAIL %s: %s\n", name, msg);
        clipcl_test_fails++;
        return 1;
    }
    if (!pre.is_f32 || pre.ndim != 4 || pre.shape[0] != 1 ||
        pre.shape[1] != 3 || pre.shape[2] != clipcl_vision_size(v) ||
        pre.shape[3] != clipcl_vision_size(v)) {
        fprintf(stderr, "FAIL %s: unexpected input shape\n", name);
        npy_free(&pre);
        clipcl_test_fails++;
        return 1;
    }
    embed = malloc(CLIPCL_VISION_PROJ * sizeof(float));
    for (i = 0; i < NCAP; i++) {
        snprintf(path, sizeof(path), GOLDEN_DIR "/%s_vision_block_%d.npy", name,
                 cap_blocks[i]);
        if (npy_load(path, &cap_ref[i], msg, sizeof(msg)) != 0) {
            fprintf(stderr, "FAIL %s: %s\n", name, msg);
            clipcl_test_fails++;
            ok = 0;
            break;
        }
        got[i] = malloc(cap_ref[i].nelem * sizeof(float));
        if (!got[i] || !embed) {
            fprintf(stderr, "FAIL %s: out of memory\n", name);
            clipcl_test_fails++;
            ok = 0;
            break;
        }
    }
    if (ok) {
        snprintf(path, sizeof(path), GOLDEN_DIR "/%s_image_embedding.npy",
                 name);
        if (npy_load(path, &emb_ref, msg, sizeof(msg)) != 0) {
            fprintf(stderr, "FAIL %s: %s\n", name, msg);
            clipcl_test_fails++;
            ok = 0;
        }
    }
    if (ok) {
        struct ocl_backend *bo = clipcl_vision_ocl(v);

        img =
            ocl_upload(bo, pre.data, pre.nelem * sizeof(float), "vision input");
        if (clipcl_vision_run(v, img, embed, cap_blocks, got, NCAP, msg,
                              sizeof(msg)) != 0) {
            fprintf(stderr, "FAIL %s: %s\n", name, msg);
            clipcl_test_fails++;
        }
        ocl_release(bo, &img);
    }
    npy_free(&pre);
    {
        double worst = 0.0, worst_cos = 1.0;

        for (i = 0; i < NCAP; i++) {
            if (!ok || !got[i])
                continue;
            if (block_tol > 0.0) {
                double r = rel_l2(got[i], cap_ref[i].data, cap_ref[i].nelem);

                if (r > worst)
                    worst = r;
                CHECK_MSG(r <= block_tol,
                          "%s block %d: relative L2 %.3e > %.0e", name,
                          cap_blocks[i], r, block_tol);
            }
            npy_free(&cap_ref[i]);
            free(got[i]);
        }
        if (ok) {
            double c = cosine(embed, emb_ref.data, CLIPCL_VISION_PROJ);

            worst_cos = c;
            CHECK_MSG(c >= cos_tol, "%s embedding: cosine %.6f < %.4f", name, c,
                      cos_tol);
            npy_free(&emb_ref);
        }
        if (ok) {
            if (block_tol > 0.0)
                printf("  %s: block relative L2 %.2e, embedding cosine %.6f\n",
                       name, worst, worst_cos);
            else
                printf("  %s: embedding cosine %.6f\n", name, worst_cos);
        }
    }
    free(embed);
    return clipcl_test_fails != fails_before;
}

int main(void)
{
    char root[512], st_path[768], err[512], msg[256];
    struct ocl_backend ocl, ocl_h;
    struct ops ops, opsh;
    struct clipcl_vision *v, *vh;
    const char *why = NULL;
    int i;

    clipcl_test_models(root, sizeof(root));
    snprintf(st_path, sizeof(st_path),
             "%s/geoclip/clip-vit-large-patch14/model.safetensors", root);
    if (!clipcl_test_fexists(st_path))
        TEST_SKIP(st_path);

    if (ocl_init(&ocl, NULL, -1, 0, &why, err, sizeof err) != 0)
        TEST_SKIP(err);
    printf("device: %s [%s], profile %s (%s)\n", ocl.device_name,
           ocl.platform_name, ocl_arch_name(ocl.arch), why);
    ops_init(&ops, &ocl);
    v = clipcl_vision_load(&ops, st_path, 224, msg, sizeof msg);
    if (!v) {
        fprintf(stderr, "FAIL: %s\n", msg);
        return 1;
    }
    for (i = 0; i < NIMAGES; i++)
        check_image(v, images[i], 1e-4, 0.9999);
    clipcl_vision_free(v);
    ops_free(&ops);
    ocl_free(&ocl);

    /* precision=fp16: the weights go up as half, the arithmetic stays
     * float; only the embedding tolerance is spec'd for this path. */
    if (ocl_init(&ocl_h, NULL, -1, 1, &why, err, sizeof err) == 0) {
        printf("fp16-weight device: %s [%s]\n", ocl_h.device_name,
               ocl_h.platform_name);
        ops_init(&opsh, &ocl_h);
        vh = clipcl_vision_load(&opsh, st_path, 224, msg, sizeof msg);
        if (!vh) {
            fprintf(stderr, "FAIL fp16: %s\n", msg);
            return 1;
        }
        for (i = 0; i < NIMAGES; i++)
            check_image(vh, images[i], 0.0, 0.999);
        clipcl_vision_free(vh);
        ops_free(&opsh);
        ocl_free(&ocl_h);
    }
    else
        printf("note: fp16-weight program unavailable (%s)\n", err);

    if (getenv("CLIPCL_PROFILE_KERNELS") && *getenv("CLIPCL_PROFILE_KERNELS") &&
        strcmp(getenv("CLIPCL_PROFILE_KERNELS"), "0") != 0)
        ops_report();
    return clipcl_test_done("test_vision");
}