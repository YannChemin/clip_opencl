/* SPDX-License-Identifier: Unlicense
 * test_streetclip.c — P7: StreetCLIP (CLIP ViT-L/14-336 fine-tuned
 * for geolocalisation; HF geolocal/StreetCLIP, CC-BY-NC-4.0 — the
 * weights are optional, the test skips without them).
 *
 * Against the P0 goldens of tests/ref/make_streetclip_reference.py,
 * for the model card's two example photos and their widget candidate
 * labels:
 *  - preprocessing: the photos decoded with GDAL through
 *    clipcl_preprocess at 336, bit-exact (as P3);
 *  - the vision tower at 336 (577 tokens, exercised here for the
 *    first time): blocks 0, 11, 23 relative L2 <= 1e-4, the 768-float
 *    embedding cosine >= 0.9999;
 *  - text: the candidate-label ids exact, embeddings cosine >=
 *    0.9999;
 *  - rank: the label order identical to the golden full sort and the
 *    probabilities within 1e-3 (TODO section 6);
 *  - fp16 weights: embedding cosine >= 0.999, rank order identical
 *    (probabilities are not spec'd for that path: exp(logit_scale)
 *    ~ 100 amplifies a 1e-3 cosine error into a large probability
 *    error, while the card's rank margins are ~0.9 vs ~0.08).
 * Skips (exit 77) without the weights or the goldens.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <gdal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "npy.h"
#include "ops.h"
#include "preprocess.h"
#include "streetclip.h"
#include "test_util.h"

#ifndef CLIPCL_SRC_DIR
#define CLIPCL_SRC_DIR "."
#endif
#define GOLDEN_DIR CLIPCL_SRC_DIR "/tests/ref/golden"

/* The model card's widget candidate labels, verbatim (the
 * "Phillipines" spelling is the card's). */
static const char *labels_nagasaki[] = {"China",       "South Korea", "Japan",
                                        "Phillipines", "Taiwan",      "Vietnam",
                                        "Cambodia"};
static const char *labels_sanfrancisco[] = {"San Jose",      "San Diego",
                                            "Los Angeles",   "Las Vegas",
                                            "San Francisco", "Seattle"};

struct st_image {
    const char *name;    /* golden prefix: streetclip_<name>_... */
    const char *file;    /* the photo in the models dir */
    const char **labels; /* the card's candidate labels */
    int nlab;
};

static const struct st_image st_images[] = {
    {"nagasaki", "nagasaki.jpg", labels_nagasaki, 7},
    {"sanfrancisco", "sanfrancisco.jpeg", labels_sanfrancisco, 6},
};
#define NIMAGES ((int)(sizeof(st_images) / sizeof(st_images[0])))

static const int cap_blocks[] = {0, 11, 23};
#define NCAP ((int)(sizeof(cap_blocks) / sizeof(cap_blocks[0])))

/* ---------------- GDAL decode (as test_preprocess.c) ---------------- */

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

/* Bit-exact float comparison: reports the first difference and
 * returns the number of differing elements (0 when identical). */
static int cmp_f32_exact(const char *what, const float *got, const float *ref,
                         size_t n)
{
    size_t i, ndiff = 0;
    size_t first = (size_t)-1;

    for (i = 0; i < n; i++) {
        if (memcmp(&got[i], &ref[i], sizeof(float)) != 0) {
            if (first == (size_t)-1)
                first = i;
            ndiff++;
        }
    }
    if (ndiff)
        fprintf(stderr,
                "FAIL %s: %zu of %zu floats differ, first at %zu "
                "(got %.9g, want %.9g)\n",
                what, ndiff, n, first, (double)got[first], (double)ref[first]);
    return (int)ndiff;
}

/* ---------------- one image through the whole chain ---------------- */

/* block_tol <= 0 skips the block comparison (the fp16 path only
 * spec's the embedding); rank_tol < 0 checks the rank order only. */
static void check_image(struct clipcl_streetclip *s, const char *root,
                        const struct st_image *im, double block_tol,
                        double cos_tol, double rank_tol)
{
    char path[768], photo[768], msg[1024], what[160];
    struct npy_array pre, pre_golden, emb_ref, ids_ref, temb_ref, rank_ref;
    struct npy_array cap_ref[NCAP];
    struct clipcl_raw_image raw_img;
    float *got_cap[NCAP], *embed, *temb, *rank_prob, *pp = NULL;
    int *got_order, ids[CLIPCL_TEXT_CONTEXT];
    cl_mem img;
    int i, j, l, fails_before = clipcl_test_fails;

    memset(cap_ref, 0, sizeof(cap_ref));
    memset(got_cap, 0, sizeof(got_cap));
    embed = calloc(CLIPCL_TEXT_WIDTH, sizeof(float));
    temb = calloc((size_t)im->nlab * CLIPCL_TEXT_WIDTH, sizeof(float));
    rank_prob = calloc((size_t)im->nlab, sizeof(float));
    got_order = calloc((size_t)im->nlab, sizeof(int));
    if (!embed || !temb || !rank_prob || !got_order) {
        fprintf(stderr, "FAIL %s: out of memory\n", im->name);
        clipcl_test_fails++;
        goto out;
    }

    /* --- preprocessing: the photo through clipcl_preprocess, the
     * golden bit-exact (the photo may be absent: skip the section). */
    snprintf(photo, sizeof(photo), "%s/streetclip/%s", root, im->file);
    snprintf(path, sizeof(path), GOLDEN_DIR "/streetclip_%s_preprocessed.npy",
             im->name);
    if (access(photo, R_OK) != 0) {
        printf("  note: %s absent, preprocessing section skipped\n", im->file);
    }
    else if (gdal_decode(photo, &pre, msg, sizeof msg) != 0) {
        fprintf(stderr, "FAIL %s: %s\n", im->name, msg);
        clipcl_test_fails++;
    }
    else {
        raw_img.width = pre.shape[1];
        raw_img.height = pre.shape[0];
        raw_img.channels = pre.shape[2];
        raw_img.data = pre.data;
        pp = malloc(3 * CLIPCL_STREETCLIP_SIZE * CLIPCL_STREETCLIP_SIZE *
                    sizeof(float));
        if (!pp) {
            fprintf(stderr, "FAIL %s: out of memory\n", im->name);
            clipcl_test_fails++;
        }
        else if (clipcl_preprocess(&raw_img, CLIPCL_STREETCLIP_SIZE, pp, msg,
                                   sizeof msg) != 0) {
            fprintf(stderr, "FAIL %s preprocess: %s\n", im->name, msg);
            clipcl_test_fails++;
        }
        else if (npy_load(path, &pre_golden, msg, sizeof msg) != 0) {
            fprintf(stderr, "FAIL %s: %s\n", im->name, msg);
            clipcl_test_fails++;
        }
        else {
            snprintf(what, sizeof(what), "%s preprocess (336)", im->name);
            clipcl_test_fails +=
                cmp_f32_exact(what, pp, pre_golden.data, pre_golden.nelem);
            npy_free(&pre_golden);
        }
        free(pp);
        pp = NULL;
        npy_free(&pre);
    }

    /* --- vision: the golden preprocessed input through the tower. */
    snprintf(path, sizeof(path), GOLDEN_DIR "/streetclip_%s_preprocessed.npy",
             im->name);
    if (npy_load(path, &pre, msg, sizeof msg) != 0) {
        fprintf(stderr, "FAIL %s: %s\n", im->name, msg);
        clipcl_test_fails++;
        goto out;
    }
    if (!pre.is_f32 || pre.ndim != 4 || pre.shape[0] != 1 ||
        pre.shape[1] != 3 || pre.shape[2] != CLIPCL_STREETCLIP_SIZE ||
        pre.shape[3] != CLIPCL_STREETCLIP_SIZE) {
        fprintf(stderr, "FAIL %s: unexpected preprocessed shape\n", im->name);
        npy_free(&pre);
        clipcl_test_fails++;
        goto out;
    }
    for (i = 0; i < NCAP; i++) {
        if (block_tol <= 0.0)
            continue;
        snprintf(path, sizeof(path),
                 GOLDEN_DIR "/streetclip_%s_vision_block_%d.npy", im->name,
                 cap_blocks[i]);
        if (npy_load(path, &cap_ref[i], msg, sizeof msg) != 0) {
            fprintf(stderr, "FAIL %s: %s\n", im->name, msg);
            clipcl_test_fails++;
            npy_free(&pre);
            goto out;
        }
        got_cap[i] = malloc(cap_ref[i].nelem * sizeof(float));
        if (!got_cap[i]) {
            fprintf(stderr, "FAIL %s: out of memory\n", im->name);
            clipcl_test_fails++;
            npy_free(&pre);
            goto out;
        }
    }
    img = ocl_upload(clipcl_streetclip_ocl(s), pre.data,
                     pre.nelem * sizeof(float), "streetclip input");
    if (clipcl_streetclip_image(s, img, embed, cap_blocks, got_cap,
                                block_tol > 0.0 ? NCAP : 0, msg,
                                sizeof msg) != 0) {
        fprintf(stderr, "FAIL %s vision: %s\n", im->name, msg);
        clipcl_test_fails++;
    }
    ocl_release(clipcl_streetclip_ocl(s), &img);
    npy_free(&pre);
    for (i = 0; i < NCAP; i++) {
        double r;

        if (!got_cap[i])
            continue;
        r = clipcl_test_rel_l2(got_cap[i], cap_ref[i].data, cap_ref[i].nelem);
        snprintf(what, sizeof(what), "%s vision block %d", im->name,
                 cap_blocks[i]);
        CHECK_MSG(r <= block_tol, "%s: relative L2 %.3e > %g", what, r,
                  block_tol);
    }
    if (clipcl_test_fails > fails_before)
        goto out;

    /* --- text: the card's labels, ids exact, embeddings close. */
    snprintf(path, sizeof(path), GOLDEN_DIR "/streetclip_%s_text_input_ids.npy",
             im->name);
    if (npy_load(path, &ids_ref, msg, sizeof msg) != 0) {
        fprintf(stderr, "FAIL %s: %s\n", im->name, msg);
        clipcl_test_fails++;
        goto out;
    }
    if (!ids_ref.is_i8 || ids_ref.ndim != 2 || ids_ref.shape[0] != im->nlab ||
        ids_ref.shape[1] != CLIPCL_TEXT_CONTEXT) {
        fprintf(stderr, "FAIL %s: unexpected text ids shape\n", im->name);
        npy_free(&ids_ref);
        clipcl_test_fails++;
        goto out;
    }
    for (l = 0; l < im->nlab; l++) {
        if (clipcl_streetclip_tokenize(s, im->labels[l], ids, msg,
                                       sizeof msg) != CLIPCL_TEXT_CONTEXT) {
            fprintf(stderr, "FAIL %s tokenize <%s>: %s\n", im->name,
                    im->labels[l], msg);
            clipcl_test_fails++;
            continue;
        }
        for (j = 0; j < CLIPCL_TEXT_CONTEXT; j++) {
            int want =
                (int)((const int64_t *)ids_ref
                          .data)[(size_t)l * CLIPCL_TEXT_CONTEXT + (size_t)j];

            if (ids[j] != want) {
                fprintf(stderr, "FAIL %s: label <%s> token %d is %d, want %d\n",
                        im->name, im->labels[l], j, ids[j], want);
                clipcl_test_fails++;
                break;
            }
        }
        if (clipcl_streetclip_text(s, ids, CLIPCL_TEXT_CONTEXT,
                                   temb + (size_t)l * CLIPCL_TEXT_WIDTH, msg,
                                   sizeof msg) != 0) {
            fprintf(stderr, "FAIL %s text <%s>: %s\n", im->name, im->labels[l],
                    msg);
            clipcl_test_fails++;
        }
    }
    npy_free(&ids_ref);
    snprintf(path, sizeof(path),
             GOLDEN_DIR "/streetclip_%s_text_embeddings.npy", im->name);
    if (npy_load(path, &temb_ref, msg, sizeof msg) != 0) {
        fprintf(stderr, "FAIL %s: %s\n", im->name, msg);
        clipcl_test_fails++;
        goto out;
    }
    if (!temb_ref.is_f32 || temb_ref.ndim != 2 ||
        temb_ref.shape[0] != im->nlab ||
        temb_ref.shape[1] != CLIPCL_TEXT_WIDTH) {
        fprintf(stderr, "FAIL %s: unexpected text embedding shape\n", im->name);
        npy_free(&temb_ref);
        clipcl_test_fails++;
        goto out;
    }
    for (l = 0; l < im->nlab; l++) {
        double c = clipcl_test_cosine(temb + (size_t)l * CLIPCL_TEXT_WIDTH,
                                      (const float *)temb_ref.data +
                                          (size_t)l * CLIPCL_TEXT_WIDTH,
                                      CLIPCL_TEXT_WIDTH);

        snprintf(what, sizeof(what), "%s text embed <%s>", im->name,
                 im->labels[l]);
        CHECK_MSG(c >= cos_tol, "%s: cosine %.6f < %g", what, c, cos_tol);
    }
    npy_free(&temb_ref);

    /* --- image embedding against the golden. */
    snprintf(path, sizeof(path),
             GOLDEN_DIR "/streetclip_%s_image_embedding.npy", im->name);
    if (npy_load(path, &emb_ref, msg, sizeof msg) != 0) {
        fprintf(stderr, "FAIL %s: %s\n", im->name, msg);
        clipcl_test_fails++;
        goto out;
    }
    {
        double c = clipcl_test_cosine(embed, emb_ref.data, CLIPCL_TEXT_WIDTH);

        snprintf(what, sizeof(what), "%s image embedding", im->name);
        CHECK_MSG(c >= cos_tol, "%s: cosine %.6f < %g", what, c, cos_tol);
        printf("  %s: image embedding cosine %.6f", im->name, c);
        if (block_tol > 0.0)
            printf(", blocks 0/11/23 relative L2 <= %g", block_tol);
        printf("\n");
    }
    npy_free(&emb_ref);
    if (clipcl_test_fails > fails_before)
        goto out;

    /* --- rank: order identical, probabilities within rank_tol. */
    snprintf(path, sizeof(path), GOLDEN_DIR "/streetclip_%s_rank_idx.npy",
             im->name);
    if (npy_load(path, &rank_ref, msg, sizeof msg) != 0) {
        fprintf(stderr, "FAIL %s: %s\n", im->name, msg);
        clipcl_test_fails++;
        goto out;
    }
    if (!rank_ref.is_i8 || rank_ref.ndim != 2 || rank_ref.shape[0] != 1 ||
        rank_ref.shape[1] != im->nlab) {
        fprintf(stderr, "FAIL %s: unexpected rank shape\n", im->name);
        npy_free(&rank_ref);
        clipcl_test_fails++;
        goto out;
    }
    if (clipcl_streetclip_rank(s, embed, temb, im->nlab, got_order, rank_prob,
                               msg, sizeof msg) != 0) {
        fprintf(stderr, "FAIL %s rank: %s\n", im->name, msg);
        clipcl_test_fails++;
        npy_free(&rank_ref);
        goto out;
    }
    {
        int rank_fails_before = clipcl_test_fails;
        double worst = 0.0;

        for (j = 0; j < im->nlab; j++) {
            int want = (int)((const int64_t *)rank_ref.data)[(size_t)j];

            if (got_order[j] != want) {
                fprintf(stderr,
                        "FAIL %s: rank position %d is label %d, want %d\n",
                        im->name, j, got_order[j], want);
                clipcl_test_fails++;
            }
        }
        if (rank_tol >= 0.0) {
            struct npy_array rp;

            snprintf(path, sizeof(path),
                     GOLDEN_DIR "/streetclip_%s_rank_prob.npy", im->name);
            if (npy_load(path, &rp, msg, sizeof msg) == 0) {
                for (j = 0; j < im->nlab; j++) {
                    /* the golden sorts by rank position; rank_prob is
                     * indexed by label, so follow the golden's order */
                    int gidx = (int)((const int64_t *)rank_ref.data)[(size_t)j];
                    double dp =
                        fabs((double)rank_prob[gidx] -
                             (double)((const float *)rp.data)[(size_t)j]);

                    if (dp > worst)
                        worst = dp;
                }
                npy_free(&rp);
            }
            else {
                fprintf(stderr, "FAIL %s: %s\n", im->name, msg);
                clipcl_test_fails++;
            }
            snprintf(what, sizeof(what), "%s rank probabilities", im->name);
            CHECK_MSG(worst <= rank_tol, "%s: max |dp| %.3e > %g", what, worst,
                      rank_tol);
        }
        if (clipcl_test_fails == rank_fails_before) {
            printf("  %s: rank order identical", im->name);
            if (rank_tol >= 0.0)
                printf(", max |dp| %.3e", worst);
            printf("\n");
        }
        npy_free(&rank_ref);
    }

out:
    for (i = 0; i < NCAP; i++) {
        free(got_cap[i]);
        npy_free(&cap_ref[i]);
    }
    free(embed);
    free(temb);
    free(rank_prob);
    free(got_order);
    free(pp);
}

int main(void)
{
    char root[512], bin_path[768], vocab_path[768], merges_path[768];
    char path[768], err[512], msg[512];
    struct ocl_backend ocl, ocl_h;
    struct ops ops, opsh;
    struct clipcl_streetclip *s, *sh;
    const char *env = getenv("CLIPCL_PROFILE_KERNELS"), *why = NULL;
    int i;

    clipcl_test_models(root, sizeof(root));
    snprintf(bin_path, sizeof(bin_path), "%s/streetclip/pytorch_model.bin",
             root);
    snprintf(vocab_path, sizeof(vocab_path), "%s/streetclip/vocab.json", root);
    snprintf(merges_path, sizeof(merges_path), "%s/streetclip/merges.txt",
             root);
    if (!clipcl_test_fexists(bin_path) || !clipcl_test_fexists(vocab_path) ||
        !clipcl_test_fexists(merges_path))
        TEST_SKIP("StreetCLIP weights missing (optional, CC-BY-NC-4.0)");
    snprintf(path, sizeof(path),
             GOLDEN_DIR "/streetclip_nagasaki_preprocessed.npy");
    if (!clipcl_test_fexists(path))
        TEST_SKIP(
            "StreetCLIP goldens missing (run make_streetclip_reference.py)");

    GDALAllRegister();
    if (ocl_init(&ocl, clipcl_test_device(), -1, 0, &why, err, sizeof err) != 0)
        TEST_SKIP(err);
    printf("device: %s [%s], profile %s\n", ocl.device_name, ocl.platform_name,
           ocl_arch_name(ocl.arch));
    ops_init(&ops, &ocl);
    s = clipcl_streetclip_load(&ops, bin_path, vocab_path, merges_path, msg,
                               sizeof msg);
    if (!s) {
        fprintf(stderr, "FAIL: %s\n", msg);
        return 1;
    }
    printf("  logit_scale %.6f (exp %.3f)\n", clipcl_streetclip_logit_scale(s),
           exp(clipcl_streetclip_logit_scale(s)));

    for (i = 0; i < NIMAGES; i++)
        check_image(s, root, &st_images[i], 1e-4, 0.9999, 1e-3);

    clipcl_streetclip_free(s);
    ops_free(&ops);
    ocl_free(&ocl);

    /* --- fp16 weights: embedding cosine and rank order only. --- */
    if (ocl_init(&ocl_h, clipcl_test_device(), -1, 1, &why, err, sizeof err) ==
        0) {
        printf("fp16-weight device: %s [%s]\n", ocl_h.device_name,
               ocl_h.platform_name);
        ops_init(&opsh, &ocl_h);
        sh = clipcl_streetclip_load(&opsh, bin_path, vocab_path, merges_path,
                                    msg, sizeof msg);
        if (!sh) {
            fprintf(stderr, "FAIL fp16: %s\n", msg);
            return 1;
        }
        for (i = 0; i < NIMAGES; i++)
            check_image(sh, root, &st_images[i], 0.0, 0.999, -1.0);
        clipcl_streetclip_free(sh);
        ops_free(&opsh);
        ocl_free(&ocl_h);
    }
    else
        printf("note: fp16-weight program unavailable (%s)\n", err);

    if (env && *env && strcmp(env, "0") != 0)
        ops_report();
    return clipcl_test_done("test_streetclip");
}