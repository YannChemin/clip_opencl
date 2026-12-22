/* SPDX-License-Identifier: Unlicense
 * test_api.c — P8: the public C API (include/clipcl.h).
 *
 * The only test that links libclipcl as a library (the others compile
 * the internals): it exercises the public surface end to end.
 *  - version and ABI, profile/precision/kind parsing, the models root
 *    and the per-kind folders, presence counts;
 *  - context creation and reporting, progress and log callbacks,
 *    device-selection and bad-argument error paths;
 *  - CLIP L14: text embeddings against the goldens, and — when the
 *    Kauai photo is present — the image embedding, the RGBA and
 *    padded-stride variants, and the zero-shot rank against the
 *    golden logits and probabilities (fp32 and fp16);
 *  - GeoCLIP: the default 100 000-point gallery and the top-5
 *    geolocation against the goldens, custom CSV galleries with their
 *    disk cache, and the unsupported-operation errors;
 *  - StreetCLIP (optional, CC-BY-NC-4.0): the card photo's rank and
 *    embeddings through the public API against the goldens;
 *  - offline fetch of a fully present model and of an empty root.
 * Skips (exit 77) without the weights or a device; the
 * photo-dependent checks skip themselves without the photos.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dirent.h>
#include <gdal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <clipcl.h>

#include "npy.h"
#include "test_util.h"

#ifndef CLIPCL_SRC_DIR
#define CLIPCL_SRC_DIR "."
#endif
#define GOLDEN_DIR CLIPCL_SRC_DIR "/tests/ref/golden"

#define EMB_W 768 /* the CLIP embedding width (not in the public API) */
#define N_PROMPTS 5

/* The five golden prompts, in the order of meta.json's text_prompts
 * (the rows of text_embeddings.npy and of kauai_text_logits.npy). */
static const char *prompts[N_PROMPTS] = {
    "a photo of a street", "a photo of a beach", "a photo of a mountain",
    "Paris, France", "New York City, United States"};

/* The model card's widget labels, verbatim (the "Phillipines"
 * spelling is the card's). */
static const char *labels_nagasaki[] = {"China",       "South Korea", "Japan",
                                        "Phillipines", "Taiwan",      "Vietnam",
                                        "Cambodia"};
#define N_NAGASAKI ((int)(sizeof(labels_nagasaki) / sizeof(labels_nagasaki[0])))

/* The golden Kauai top-5 geolocation (meta.json's geoclip_top5):
 * float32 gallery coordinates and softmax probabilities over the
 * 100 000-point gallery. */
static const double kauai_top5_lat[5] = {22.197973251342773, 22.178503036499023,
                                         22.175880432128906, 22.175119400024414,
                                         22.150224685668945};
static const double kauai_top5_lon[5] = {
    -159.6219024658203, -159.65005493164062, -159.6542205810547,
    -159.65589904785156, -159.66355895996094};
static const double kauai_top5_prob[5] = {
    0.07313380390405655, 0.07040779292583466, 0.0679362490773201,
    0.06688261032104492, 0.05267700180411339};

/* ------------------------------------------------------------------ */
/* A decoded photo: HWC uint8, 3 or 4 bands. */

struct photo {
    uint8_t *data;
    int w, h, nb;
};

static int gdal_decode(const char *path, struct photo *p, char *msg,
                       size_t msgsz)
{
    GDALDatasetH ds;
    int b, x, y;

    memset(p, 0, sizeof(*p));
    ds = GDALOpenEx(path, GDAL_OF_RASTER, NULL, NULL, NULL);
    if (!ds) {
        snprintf(msg, msgsz, "GDAL cannot open %s", path);
        return -1;
    }
    p->w = GDALGetRasterXSize(ds);
    p->h = GDALGetRasterYSize(ds);
    p->nb = GDALGetRasterCount(ds);
    if (p->w <= 0 || p->h <= 0 || p->nb < 3 || p->nb > 4) {
        snprintf(msg, msgsz, "%s: unexpected geometry %dx%d bands %d", path,
                 p->w, p->h, p->nb);
        GDALClose(ds);
        return -1;
    }
    p->data = calloc((size_t)p->w * p->h * p->nb, 1);
    if (!p->data) {
        GDALClose(ds);
        snprintf(msg, msgsz, "out of memory");
        return -1;
    }
    for (b = 0; b < p->nb; b++) {
        unsigned char *band = malloc((size_t)p->w * p->h);
        CPLErr err;

        if (!band) {
            free(p->data);
            p->data = NULL;
            GDALClose(ds);
            snprintf(msg, msgsz, "out of memory");
            return -1;
        }
        err = GDALRasterIO(GDALGetRasterBand(ds, b + 1), GF_Read, 0, 0, p->w,
                           p->h, band, p->w, p->h, GDT_Byte, 0, 0);
        if (err == CE_Failure) {
            free(band);
            free(p->data);
            p->data = NULL;
            GDALClose(ds);
            snprintf(msg, msgsz, "GDALRasterIO failed on %s band %d", path, b);
            return -1;
        }
        for (y = 0; y < p->h; y++)
            for (x = 0; x < p->w; x++)
                p->data[((size_t)y * p->w + x) * p->nb + b] =
                    band[(size_t)y * p->w + x];
        free(band);
    }
    GDALClose(ds);
    return 0;
}

static void photo_free(struct photo *p)
{
    free(p->data);
    p->data = NULL;
}

/* ------------------------------------------------------------------ */
/* Progress and log callbacks: counted, never failing. */

static int pg_calls, log_calls;
static double pg_last;

static void on_progress(void *user, double fraction, const char *stage)
{
    (void)user;
    (void)stage;
    pg_calls++;
    if (fraction >= pg_last)
        pg_last = fraction;
}

static void on_log(void *user, int level, const char *msg)
{
    (void)user;
    (void)level;
    (void)msg;
    log_calls++;
}

/* The golden logits are (1, 5) in prompt order; the API ranks. The
 * expected order is the golden's own: descending, equal values in
 * ascending index order (torch.topk semantics). */
static void expected_order(const float *logits, int n, int *order)
{
    int i, j;

    for (i = 0; i < n; i++)
        order[i] = i;
    for (i = 1; i < n; i++) {
        int v = order[i];
        double dv = (double)logits[v];

        for (j = i - 1; j >= 0 && (double)logits[order[j]] < dv; j--)
            order[j + 1] = order[j];
        order[j + 1] = v;
    }
}

/* The number of gallery-*.bin caches under dir. */
static int count_caches(const char *dir)
{
    DIR *d = opendir(dir);
    struct dirent *e;
    int n = 0;

    if (!d)
        return 0;
    while ((e = readdir(d)))
        if (strncmp(e->d_name, "gallery-", 8) == 0)
            n++;
    closedir(d);
    return n;
}

/* Write a "LAT,LON" CSV (header + n rows) from the first n data rows
 * of src, tracking their bounding box. Returns 0, or -1 with msg. */
static int write_csv_subset(const char *src, const char *dst, int n,
                            double *lat_min, double *lat_max, double *lon_min,
                            double *lon_max, char *msg, size_t msgsz)
{
    FILE *in = fopen(src, "rb"), *out = fopen(dst, "wb");
    char line[128];
    int i = 0;

    *lat_min = *lon_min = 1e30;
    *lat_max = *lon_max = -1e30;
    if (!in || !out) {
        if (in)
            fclose(in);
        if (out)
            fclose(out);
        snprintf(msg, msgsz, "cannot open %s or %s", src, dst);
        return -1;
    }
    if (!fgets(line, sizeof(line), in)) { /* header */
        fclose(in);
        fclose(out);
        snprintf(msg, msgsz, "%s is empty", src);
        return -1;
    }
    fputs("LAT,LON\n", out);
    while (i < n && fgets(line, sizeof(line), in)) {
        double lat, lon;

        if (sscanf(line, "%lf,%lf", &lat, &lon) != 2)
            continue;
        fputs(line, out);
        if (lat < *lat_min)
            *lat_min = lat;
        if (lat > *lat_max)
            *lat_max = lat;
        if (lon < *lon_min)
            *lon_min = lon;
        if (lon > *lon_max)
            *lon_max = lon;
        i++;
    }
    fclose(in);
    fclose(out);
    if (i < n) {
        snprintf(msg, msgsz, "%s holds only %d rows", src, i);
        return -1;
    }
    return 0;
}

int main(void)
{
    char root[1024], err[4096], what[2048], path[2048], tmpdir[64];
    char clip_dir[1024], geo_dir[1024], st_dir[1024];
    char kauai_kp[1024];
    struct npy_array ref;
    clipcl_ctx *ctx = NULL, *ctx16 = NULL;
    clipcl_model *m_clip = NULL, *m_geo = NULL, *m_st = NULL;
    const char *kauai_path = NULL;
    struct photo kauai;
    uint8_t dummy[4 * 4 * 3]; /* for the argument checks */
    float dummy_emb[EMB_W];
    int np, nm, i, j, have_clip, have_geo, have_st;
    float *emb = NULL, *temb = NULL;
    int order[64], want[64];
    float probs[64];
    clipcl_geo_pred top[5];
    double c, dp, worst;

    printf("test_api\n");
    GDALAllRegister();
    snprintf(tmpdir, sizeof tmpdir, "/tmp/clipcl_api_XXXXXX");
    if (!mkdtemp(tmpdir)) {
        snprintf(tmpdir, sizeof tmpdir, "/tmp/clipcl_api_test_%d",
                 (int)getpid());
        mkdir(tmpdir, 0700);
    }

    /* ---- version, ABI, parsing ------------------------------------ */
    CHECK_MSG(strcmp(clipcl_version(), CLIPCL_VERSION) == 0, "version %s",
              clipcl_version());
    CHECK(clipcl_abi_version() == CLIPCL_ABI_VERSION);
    CHECK(clipcl_abi_version() == 0); /* the SOVERSION */

    {
        static const char *pn[] = {"auto", "cpu", "igpu", "dgpu", "egpu"};
        int k;

        for (k = 0; k <= 4; k++) {
            CHECK_MSG(clipcl_profile_parse(pn[k]) == k, "profile <%s>", pn[k]);
            CHECK(clipcl_profile_name((clipcl_profile)k) != NULL &&
                  strcmp(clipcl_profile_name((clipcl_profile)k), pn[k]) == 0);
        }
        CHECK_MSG(clipcl_profile_parse("IGPU") == CLIPCL_PROFILE_IGPU,
                  "case-insensitive profile");
        CHECK(clipcl_profile_parse("npu") == -1);
        CHECK(clipcl_profile_parse(NULL) == -1);
        CHECK(clipcl_profile_name((clipcl_profile)99) == NULL);
        CHECK(clipcl_precision_parse("fp32") == CLIPCL_PRECISION_FP32);
        CHECK(clipcl_precision_parse("FP16") == CLIPCL_PRECISION_FP16);
        CHECK(clipcl_precision_parse("int8") == -1);
        CHECK(strcmp(clipcl_model_kind_name(CLIPCL_CLIP_L14), "clip") == 0);
        CHECK(strcmp(clipcl_model_kind_name(CLIPCL_STREETCLIP), "streetclip") ==
              0);
        CHECK(strcmp(clipcl_model_kind_name(CLIPCL_GEOCLIP), "geoclip") == 0);
        CHECK(clipcl_model_kind_name((clipcl_model_kind)99) == NULL);
    }

    /* ---- the models root and the per-kind folders ------------------ */
    clipcl_test_models(root, sizeof root);
    unsetenv("CLIPCL_MODELS");
    {
        char buf[1024];

        CHECK(clipcl_default_models_dir(buf, sizeof buf) == 0);
        CHECK_MSG(strcmp(buf, root) == 0, "default root <%s> != <%s>", buf,
                  root);
        CHECK(clipcl_default_models_dir(buf, 3) == -1); /* too small */
    }
    setenv("CLIPCL_MODELS", root, 1); /* the rest resolves here */
    CHECK(clipcl_model_dir(CLIPCL_CLIP_L14, NULL, clip_dir, sizeof clip_dir) ==
          0);
    snprintf(what, sizeof what, "%s/geoclip/clip-vit-large-patch14", root);
    CHECK(strcmp(clip_dir, what) == 0);
    CHECK(clipcl_model_dir(CLIPCL_STREETCLIP, NULL, st_dir, sizeof st_dir) ==
          0);
    snprintf(what, sizeof what, "%s/streetclip", root);
    CHECK(strcmp(st_dir, what) == 0);
    CHECK(clipcl_model_dir(CLIPCL_GEOCLIP, NULL, geo_dir, sizeof geo_dir) == 0);
    snprintf(what, sizeof what, "%s/geoclip", root);
    CHECK(strcmp(geo_dir, what) == 0);
    CHECK(clipcl_model_dir(CLIPCL_CLIP_L14, "/custom", clip_dir,
                           sizeof clip_dir) == 0);
    CHECK(strcmp(clip_dir, "/custom/geoclip/clip-vit-large-patch14") == 0);
    CHECK(clipcl_model_dir((clipcl_model_kind)99, NULL, clip_dir,
                           sizeof clip_dir) == -1);

    CHECK(clipcl_models_present(CLIPCL_CLIP_L14, NULL, &np, &nm) == CLIPCL_OK);
    CHECK_MSG(np + nm == 3, "clip present %d + missing %d != 3", np, nm);
    CHECK(clipcl_models_present(CLIPCL_STREETCLIP, NULL, &np, &nm) ==
          CLIPCL_OK);
    CHECK_MSG(np + nm == 3, "streetclip present %d + missing %d != 3", np, nm);
    CHECK(clipcl_models_present(CLIPCL_GEOCLIP, NULL, &np, &nm) == CLIPCL_OK);
    CHECK_MSG(np + nm == 5, "geoclip present %d + missing %d != 5", np, nm);
    CHECK(clipcl_models_present((clipcl_model_kind)99, NULL, NULL, NULL) ==
          CLIPCL_ERR_ARG);

    have_clip = have_geo = have_st = 0;
    clipcl_models_present(CLIPCL_CLIP_L14, NULL, &np, &nm);
    have_clip = (nm == 0);
    clipcl_models_present(CLIPCL_GEOCLIP, NULL, &np, &nm);
    have_geo = (nm == 0);
    clipcl_models_present(CLIPCL_STREETCLIP, NULL, &np, &nm);
    have_st = (nm == 0);

    /* the Kauai photo (the CLIP and GeoCLIP image checks) */
    {
        const char *env = getenv("CLIPCL_TEST_KAUAI");

        if (env && *env)
            snprintf(kauai_kp, sizeof kauai_kp, "%s", env);
        else
            snprintf(kauai_kp, sizeof kauai_kp,
                     "%s/dev/geo-clip/geoclip/images/Kauai.png",
                     getenv("HOME") ? getenv("HOME") : "");
        if (clipcl_test_fexists(kauai_kp))
            kauai_path = kauai_kp;
    }

    /* ---- context: bad device, then a good one ---------------------- */
    {
        clipcl_ctx_options o;

        clipcl_ctx_options_default(&o);
        o.device = "no-such-device-xyz";
        CHECK(clipcl_ctx_create(&o, err, sizeof err) == NULL);
        CHECK_MSG(err[0] != '\0', "bad device: no error message");
    }
    {
        clipcl_ctx_options o;

        clipcl_ctx_options_default(&o);
        o.progress = on_progress;
        o.log = on_log;
        ctx = clipcl_ctx_create(&o, err, sizeof err);
        if (!ctx)
            TEST_SKIP(err);
        CHECK(clipcl_ctx_device_name(ctx) != NULL &&
              clipcl_ctx_device_name(ctx)[0] != '\0');
        CHECK(clipcl_ctx_platform_name(ctx) != NULL);
        CHECK(clipcl_ctx_profile(ctx) >= CLIPCL_PROFILE_AUTO &&
              clipcl_ctx_profile(ctx) <= CLIPCL_PROFILE_EGPU);
        CHECK(clipcl_ctx_profile_reason(ctx) != NULL);
        CHECK(clipcl_list_devices(stdout) == 0);
        clipcl_print_profile(ctx);
    }

    /* ---- CLIP L14 --------------------------------------------------- */
    if (!have_clip) {
        printf("  clip weights missing: clip and geoclip sections skip\n");
    }
    else {
        snprintf(path, sizeof path, GOLDEN_DIR "/text_embeddings.npy");
        if (!clipcl_test_fexists(path))
            TEST_SKIP("text_embeddings golden missing");
        if (npy_load(path, &ref, err, sizeof err) != 0 || !ref.is_f32 ||
            ref.ndim != 2 || ref.shape[0] != N_PROMPTS ||
            ref.shape[1] != EMB_W) {
            fprintf(stderr, "FAIL: text_embeddings golden: %s\n", err);
            return 1;
        }
        pg_calls = log_calls = 0;
        pg_last = 0.0;
        m_clip = clipcl_model_load(ctx, CLIPCL_CLIP_L14, NULL, err, sizeof err);
        CHECK_MSG(m_clip != NULL, "clip load: %s", err);
        if (m_clip) {
            CHECK_MSG(pg_calls > 0 && pg_last >= 1.0,
                      "progress: %d calls, last %.2f", pg_calls, pg_last);
            CHECK_MSG(log_calls > 0, "log callback never called");

            /* text embeddings: cosine >= 0.9999 per prompt */
            emb = malloc(EMB_W * sizeof(float));
            temb = malloc((size_t)N_PROMPTS * EMB_W * sizeof(float));
            CHECK_MSG(clipcl_text_embed(m_clip, prompts, N_PROMPTS, temb, err,
                                        sizeof err) == CLIPCL_OK,
                      "text_embed: %s", err);
            for (i = 0; i < N_PROMPTS; i++) {
                c = clipcl_test_cosine(
                    temb + (size_t)i * EMB_W,
                    (const float *)ref.data + (size_t)i * EMB_W, EMB_W);
                CHECK_MSG(c >= 0.9999, "text [%d] cosine %.6f < 0.9999", i, c);
            }
            printf("  clip: text embeddings cosine >= 0.9999 (5 prompts)\n");
            npy_free(&ref);

            /* bad arguments and unsupported operations */
            CHECK(clipcl_text_embed(m_clip, NULL, 1, temb, err, sizeof err) ==
                  CLIPCL_ERR_ARG);
            CHECK(clipcl_text_embed(m_clip, prompts, 0, temb, err,
                                    sizeof err) == CLIPCL_ERR_ARG);
            CHECK(clipcl_text_embed(m_clip, prompts, 1, NULL, err,
                                    sizeof err) == CLIPCL_ERR_ARG);
            CHECK(clipcl_text_embed(NULL, prompts, 1, temb, err, sizeof err) ==
                  CLIPCL_ERR_ARG);
            CHECK(clipcl_image_embed(m_clip, NULL, 4, 4, 3, 12, emb, err,
                                     sizeof err) == CLIPCL_ERR_ARG);
            CHECK(clipcl_image_embed(m_clip, dummy, 0, 4, 3, 12, emb, err,
                                     sizeof err) == CLIPCL_ERR_ARG);
            CHECK(clipcl_image_embed(m_clip, dummy, 4, 4, 2, 8, emb, err,
                                     sizeof err) == CLIPCL_ERR_ARG);
            CHECK(clipcl_image_embed(m_clip, dummy, 4, 4, 3, 11, emb, err,
                                     sizeof err) == CLIPCL_ERR_ARG);
            CHECK(clipcl_image_embed(m_clip, dummy, 4, 4, 3, 12, NULL, err,
                                     sizeof err) == CLIPCL_ERR_ARG);
            CHECK(clipcl_image_embed(NULL, dummy, 4, 4, 3, 12, emb, err,
                                     sizeof err) == CLIPCL_ERR_ARG);
            CHECK(clipcl_rank(m_clip, dummy, 4, 4, 3, 12, NULL, 2, order, probs,
                              err, sizeof err) == CLIPCL_ERR_ARG);
            CHECK(clipcl_rank(m_clip, dummy, 4, 4, 3, 12, prompts, 65, order,
                              probs, err, sizeof err) == CLIPCL_ERR_ARG);
            CHECK(clipcl_rank(NULL, dummy, 4, 4, 3, 12, prompts, 2, order,
                              probs, err, sizeof err) == CLIPCL_ERR_ARG);
            CHECK(clipcl_geolocate(m_clip, dummy, 4, 4, 3, 12, 5, top, err,
                                   sizeof err) == CLIPCL_ERR_UNSUPPORTED);
            CHECK(clipcl_gallery_build(m_clip, NULL, err, sizeof err) ==
                  CLIPCL_ERR_UNSUPPORTED);

            /* a missing folder fails with a message naming it */
            CHECK(clipcl_model_load(ctx, CLIPCL_CLIP_L14, "/no-such-dir-xyz",
                                    err, sizeof err) == NULL);
            CHECK_MSG(strstr(err, "missing") != NULL, "load error: <%s>", err);
            CHECK(clipcl_model_load(ctx, (clipcl_model_kind)99, NULL, err,
                                    sizeof err) == NULL);
            CHECK_MSG(err[0] != '\0', "bad kind: no error message");
        }

        /* ---- the Kauai photo: image embedding, variants, rank ------ */
        if (!kauai_path) {
            printf("  kauai photo absent: image and rank checks skip\n");
        }
        else if (m_clip) {
            if (gdal_decode(kauai_path, &kauai, err, sizeof err) != 0) {
                fprintf(stderr, "FAIL: %s\n", err);
                return 1;
            }
            emb = malloc(EMB_W * sizeof(float));
            CHECK_MSG(clipcl_image_embed(m_clip, kauai.data, kauai.w, kauai.h,
                                         kauai.nb, kauai.w * kauai.nb, emb, err,
                                         sizeof err) == CLIPCL_OK,
                      "image_embed: %s", err);
            snprintf(path, sizeof path,
                     GOLDEN_DIR "/kauai_image_embedding.npy");
            if (npy_load(path, &ref, err, sizeof err) != 0 || !ref.is_f32 ||
                !(ref.ndim == 2 && ref.shape[0] == 1 &&
                  ref.shape[1] == EMB_W)) {
                fprintf(stderr,
                        "FAIL: image_embedding golden: ndim %d, f32 %d (%s)\n",
                        ref.ndim, ref.is_f32, err);
                return 1;
            }
            c = clipcl_test_cosine(emb, (const float *)ref.data, EMB_W);
            CHECK_MSG(c >= 0.9999, "image embedding cosine %.6f < 0.9999", c);
            printf("  clip: kauai image embedding cosine %.6f\n", c);
            npy_free(&ref);

            /* RGBA (the alpha dropped like PIL's convert("RGB")) and a
             * padded 3-channel stride: both must give the same
             * embedding. Kauai.png has 4 bands, so the padded variant
             * runs on an RGB-extracted copy. */
            {
                uint8_t *rgba = malloc((size_t)kauai.w * kauai.h * 4);
                uint8_t *rgb = malloc((size_t)kauai.w * kauai.h * 3);
                uint8_t *padded = malloc((size_t)(kauai.w * 3 + 16) * kauai.h);
                float emb2[EMB_W];
                int y, x;

                for (y = 0; y < kauai.h; y++)
                    for (x = 0; x < kauai.w; x++) {
                        int s = (y * kauai.w + x) * kauai.nb;
                        int d = (y * kauai.w + x) * 4;

                        rgba[d] = kauai.data[s];
                        rgba[d + 1] = kauai.data[s + 1];
                        rgba[d + 2] = kauai.data[s + 2];
                        rgba[d + 3] = 255;
                        rgb[((size_t)y * kauai.w + x) * 3 + 0] = kauai.data[s];
                        rgb[((size_t)y * kauai.w + x) * 3 + 1] =
                            kauai.data[s + 1];
                        rgb[((size_t)y * kauai.w + x) * 3 + 2] =
                            kauai.data[s + 2];
                    }
                CHECK(clipcl_image_embed(m_clip, rgba, kauai.w, kauai.h, 4,
                                         kauai.w * 4, emb2, err,
                                         sizeof err) == CLIPCL_OK);
                c = clipcl_test_cosine(emb2, emb, EMB_W);
                CHECK_MSG(c >= 0.999999, "RGBA embedding cosine %.9f", c);

                for (y = 0; y < kauai.h; y++)
                    memcpy(padded + (size_t)y * (kauai.w * 3 + 16),
                           rgb + (size_t)y * kauai.w * 3, (size_t)kauai.w * 3);
                CHECK(clipcl_image_embed(m_clip, padded, kauai.w, kauai.h, 3,
                                         kauai.w * 3 + 16, emb2, err,
                                         sizeof err) == CLIPCL_OK);
                c = clipcl_test_cosine(emb2, emb, EMB_W);
                CHECK_MSG(c >= 0.999999, "padded-stride cosine %.9f", c);
                printf("  clip: RGBA and padded stride match (cosine %.6f)\n",
                       c);
                free(rgba);
                free(rgb);
                free(padded);
            }

            /* the zero-shot rank against the golden logits/probs */
            snprintf(path, sizeof path, GOLDEN_DIR "/kauai_text_logits.npy");
            if (npy_load(path, &ref, err, sizeof err) != 0 || !ref.is_f32 ||
                ref.ndim != 2 || ref.shape[0] != 1 ||
                ref.shape[1] != N_PROMPTS) {
                fprintf(stderr, "FAIL: kauai_text_logits golden: %s\n", err);
                return 1;
            }
            {
                float glog[N_PROMPTS];
                struct npy_array gprob;

                memcpy(glog, ref.data, sizeof glog);
                expected_order(glog, N_PROMPTS, want);
                npy_free(&ref);
                snprintf(path, sizeof path, GOLDEN_DIR "/kauai_text_probs.npy");
                if (npy_load(path, &gprob, err, sizeof err) != 0 ||
                    !gprob.is_f32 || gprob.ndim != 2 || gprob.shape[0] != 1 ||
                    gprob.shape[1] != N_PROMPTS) {
                    fprintf(stderr, "FAIL: kauai_text_probs golden: %s\n", err);
                    return 1;
                }
                temb = realloc(temb, (size_t)N_PROMPTS * EMB_W * sizeof(float));
                CHECK_MSG(clipcl_rank(m_clip, kauai.data, kauai.w, kauai.h,
                                      kauai.nb, kauai.w * kauai.nb, prompts,
                                      N_PROMPTS, order, probs, err,
                                      sizeof err) == CLIPCL_OK,
                          "rank: %s", err);
                for (j = 0; j < N_PROMPTS; j++)
                    CHECK_MSG(order[j] == want[j],
                              "rank position %d is label %d, want %d", j,
                              order[j], want[j]);
                /* the golden probs are prompt-indexed; the API's are
                 * rank-aligned: follow the golden's own order */
                worst = 0.0;
                for (j = 0; j < N_PROMPTS; j++) {
                    dp = fabs((double)probs[j] -
                              (double)((const float *)gprob.data)[want[j]]);
                    if (dp > worst)
                        worst = dp;
                }
                CHECK_MSG(worst <= 1e-4, "rank |dp| %.3g > 1e-4", worst);
                printf("  clip: kauai rank order identical, |dp| <= %.1g\n",
                       worst);
                npy_free(&gprob);
            }
            photo_free(&kauai);
        }
    }

    /* ---- fp16 weights: the same checks, looser tolerance ------------ */
    if (have_clip) {
        clipcl_ctx_options o;
        clipcl_model *m16;

        clipcl_ctx_options_default(&o);
        o.precision = CLIPCL_PRECISION_FP16;
        ctx16 = clipcl_ctx_create(&o, err, sizeof err);
        CHECK_MSG(ctx16 != NULL, "fp16 ctx: %s", err);
        if (ctx16) {
            m16 = clipcl_model_load(ctx16, CLIPCL_CLIP_L14, NULL, err,
                                    sizeof err);
            CHECK_MSG(m16 != NULL, "fp16 clip load: %s", err);
            if (m16) {
                snprintf(path, sizeof path, GOLDEN_DIR "/text_embeddings.npy");
                if (npy_load(path, &ref, err, sizeof err) == 0) {
                    temb = malloc((size_t)N_PROMPTS * EMB_W * sizeof(float));
                    CHECK(clipcl_text_embed(m16, prompts, N_PROMPTS, temb, err,
                                            sizeof err) == CLIPCL_OK);
                    for (i = 0; i < N_PROMPTS; i++) {
                        c = clipcl_test_cosine(
                            temb + (size_t)i * EMB_W,
                            (const float *)ref.data + (size_t)i * EMB_W, EMB_W);
                        CHECK_MSG(c >= 0.999, "fp16 text [%d] cosine %.6f", i,
                                  c);
                    }
                    free(temb);
                    temb = NULL;
                    npy_free(&ref);
                }
                if (kauai_path) {
                    snprintf(path, sizeof path,
                             GOLDEN_DIR "/kauai_image_embedding.npy");
                    if (npy_load(path, &ref, err, sizeof err) == 0 &&
                        gdal_decode(kauai_path, &kauai, err, sizeof err) == 0) {
                        emb = malloc(EMB_W * sizeof(float));
                        CHECK(clipcl_image_embed(m16, kauai.data, kauai.w,
                                                 kauai.h, kauai.nb,
                                                 kauai.w * kauai.nb, emb, err,
                                                 sizeof err) == CLIPCL_OK);
                        c = clipcl_test_cosine(emb, (const float *)ref.data,
                                               EMB_W);
                        CHECK_MSG(c >= 0.999, "fp16 image cosine %.6f", c);
                        printf("  clip fp16: image cosine %.6f\n", c);
                        free(emb);
                        emb = NULL;
                        npy_free(&ref);
                        photo_free(&kauai);
                    }
                }
                clipcl_model_free(m16);
            }
        }
        clipcl_ctx_destroy(ctx16);
        ctx16 = NULL;
    }

    /* ---- GeoCLIP ---------------------------------------------------- */
    if (!have_geo) {
        printf("  geoclip weights missing: geoclip section skips\n");
    }
    else {
        m_geo = clipcl_model_load(ctx, CLIPCL_GEOCLIP, NULL, err, sizeof err);
        CHECK_MSG(m_geo != NULL, "geoclip load: %s", err);
        if (m_geo) {
            /* unsupported: the text side and the rank are CLIP things */
            CHECK(clipcl_text_embed(m_geo, prompts, 1, dummy_emb, err,
                                    sizeof err) == CLIPCL_ERR_UNSUPPORTED);
            CHECK(clipcl_rank(m_geo, dummy, 4, 4, 3, 12, prompts, 2, order,
                              probs, err,
                              sizeof err) == CLIPCL_ERR_UNSUPPORTED);

            /* the default 100 000-point gallery */
            CHECK_MSG(clipcl_gallery_build(m_geo, NULL, err, sizeof err) ==
                          CLIPCL_OK,
                      "default gallery: %s", err);

            /* top-5 geolocation against the goldens */
            if (kauai_path) {
                if (gdal_decode(kauai_path, &kauai, err, sizeof err) != 0) {
                    fprintf(stderr, "FAIL: %s\n", err);
                    return 1;
                }
                CHECK_MSG(clipcl_geolocate(m_geo, kauai.data, kauai.w, kauai.h,
                                           kauai.nb, kauai.w * kauai.nb, 5, top,
                                           err, sizeof err) == CLIPCL_OK,
                          "geolocate: %s", err);
                for (j = 0; j < 5; j++) {
                    dp = fabs((double)top[j].lat - kauai_top5_lat[j]);
                    CHECK_MSG(dp <= 1e-6, "top%d lat %.9f != %.9f", j,
                              (double)top[j].lat, kauai_top5_lat[j]);
                    dp = fabs((double)top[j].lon - kauai_top5_lon[j]);
                    CHECK_MSG(dp <= 1e-6, "top%d lon %.9f != %.9f", j,
                              (double)top[j].lon, kauai_top5_lon[j]);
                    dp = fabs((double)top[j].prob - kauai_top5_prob[j]);
                    CHECK_MSG(dp <= 1e-3, "top%d prob %.6f != %.6f", j,
                              (double)top[j].prob, kauai_top5_prob[j]);
                }
                printf("  geoclip: kauai top-5 identical, |dp| <= 1e-3\n");
                photo_free(&kauai);
            }

            /* top_k bounds */
            CHECK(clipcl_geolocate(m_geo, dummy, 4, 4, 3, 12, 0, top, err,
                                   sizeof err) == CLIPCL_ERR_ARG);
            CHECK(clipcl_geolocate(m_geo, dummy, 4, 4, 3, 12, 100001, top, err,
                                   sizeof err) == CLIPCL_ERR_ARG);
        }

        /* ---- custom galleries: a hermetic model dir of symlinks, so
         * the gallery caches land in tmpdir and the counts are exact
         * (the shared dir's caches survive previous runs). This also
         * covers loading from an explicit dir. */
        {
            clipcl_model *m_geo2 = NULL;
            /* Bounded by tmpdir[64] plus the fixed suffixes; the sizes
             * keep snprintf's worst case inside each buffer. */
            char tmpgeo[128], nested[160], src[2048];
            char csv1[512], csv2[512], csv3[512], csvsrc[1024];
            double lat_min, lat_max, lon_min, lon_max;
            int nc;

            snprintf(tmpgeo, sizeof tmpgeo, "%s/geoclip_model", tmpdir);
            snprintf(nested, sizeof nested, "%s/clip-vit-large-patch14",
                     tmpgeo);
            mkdir(tmpgeo, 0700);
            mkdir(nested, 0700);
#define SYMLINK_IN(rel)                                                        \
    do {                                                                       \
        snprintf(src, sizeof src, "%s/" rel, geo_dir);                         \
        snprintf(csvsrc, sizeof csvsrc, "%s/" rel, tmpgeo);                    \
        symlink(src, csvsrc);                                                  \
    } while (0)

            SYMLINK_IN("image_encoder_mlp_weights.pth");
            SYMLINK_IN("location_encoder_weights.pth");
            SYMLINK_IN("logit_scale_weights.pth");
            SYMLINK_IN("coordinates_100K.csv");
            snprintf(src, sizeof src,
                     "%s/clip-vit-large-patch14/model.safetensors", geo_dir);
            snprintf(csvsrc, sizeof csvsrc, "%s/model.safetensors", nested);
            symlink(src, csvsrc);
#undef SYMLINK_IN

            m_geo2 =
                clipcl_model_load(ctx, CLIPCL_GEOCLIP, tmpgeo, err, sizeof err);
            CHECK_MSG(m_geo2 != NULL, "geoclip load from dir: %s", err);
            if (m_geo2) {
                CHECK_MSG(count_caches(tmpgeo) == 0, "tmpdir not empty");

                /* a 1000-point custom gallery: new cache file */
                snprintf(csv1, sizeof csv1, "%s/gallery1000.csv", tmpdir);
                snprintf(src, sizeof src, "%s/coordinates_100K.csv", geo_dir);
                if (write_csv_subset(src, csv1, 1000, &lat_min, &lat_max,
                                     &lon_min, &lon_max, err,
                                     sizeof err) != 0) {
                    fprintf(stderr, "FAIL: %s\n", err);
                    return 1;
                }
                CHECK_MSG(clipcl_gallery_build(m_geo2, csv1, err, sizeof err) ==
                              CLIPCL_OK,
                          "custom gallery: %s", err);
                nc = count_caches(tmpgeo);
                CHECK_MSG(nc == 1, "cache count %d after first build", nc);

                /* the same CSV again: the disk cache answers */
                CHECK(clipcl_gallery_build(m_geo2, csv1, err, sizeof err) ==
                      CLIPCL_OK);
                CHECK_MSG(count_caches(tmpgeo) == 1,
                          "cache rewritten on a hit (%d caches)",
                          count_caches(tmpgeo));

                /* geolocate against it: probabilities and bbox */
                CHECK_MSG(clipcl_geolocate(m_geo2, dummy, 4, 4, 3, 12, 5, top,
                                           err, sizeof err) == CLIPCL_OK,
                          "custom geolocate: %s", err);
                {
                    double sum = 0.0;

                    for (j = 0; j < 5; j++) {
                        CHECK_MSG(top[j].prob >= 0.0 && top[j].prob <= 1.0,
                                  "top%d prob %g out of [0, 1]", j,
                                  (double)top[j].prob);
                        CHECK_MSG(top[j].lat >= lat_min - 1e-3 &&
                                      top[j].lat <= lat_max + 1e-3 &&
                                      top[j].lon >= lon_min - 1e-3 &&
                                      top[j].lon <= lon_max + 1e-3,
                                  "top%d (%g, %g) outside the CSV bbox", j,
                                  (double)top[j].lat, (double)top[j].lon);
                        sum += top[j].prob;
                    }
                    CHECK_MSG(sum <= 1.0 + 1e-6, "top-5 probs sum to %g > 1",
                              sum);
                }

                /* malformed CSVs */
                snprintf(csv2, sizeof csv2, "%s/empty.csv", tmpdir);
                {
                    FILE *f = fopen(csv2, "wb");

                    fputs("LAT,LON\n", f);
                    fclose(f);
                }
                CHECK(clipcl_gallery_build(m_geo2, csv2, err, sizeof err) ==
                      CLIPCL_ERR_IO);
                snprintf(csv3, sizeof csv3, "%s/badrows.csv", tmpdir);
                {
                    FILE *f = fopen(csv3, "wb");

                    fputs("LAT,LON\nnot,a,row\n1.5,2.5\n3.5,-4.5\n", f);
                    fclose(f);
                }
                CHECK_MSG(clipcl_gallery_build(m_geo2, csv3, err, sizeof err) ==
                              CLIPCL_OK,
                          "badrows gallery: %s", err);
                CHECK_MSG(count_caches(tmpgeo) == 2,
                          "cache count %d after badrows", count_caches(tmpgeo));
                CHECK(clipcl_geolocate(m_geo2, dummy, 4, 4, 3, 12, 2, top, err,
                                       sizeof err) == CLIPCL_OK);
                printf("  geoclip: custom galleries, cache round-trip ok\n");
                clipcl_model_free(m_geo2);
            }
        }
    }

    /* ---- StreetCLIP (optional, CC-BY-NC-4.0) ------------------------ */
    if (!have_st) {
        printf("  streetclip weights missing: streetclip section skips\n");
    }
    else {
        char nag[2048];

        snprintf(nag, sizeof nag, "%s/nagasaki.jpg", st_dir);
        if (!clipcl_test_fexists(nag)) {
            printf("  nagasaki.jpg absent: streetclip section skips\n");
        }
        else {
            m_st = clipcl_model_load(ctx, CLIPCL_STREETCLIP, NULL, err,
                                     sizeof err);
            CHECK_MSG(m_st != NULL, "streetclip load: %s", err);
            if (m_st) {
                struct npy_array ridx, rprob;

                /* geolocate is a GeoCLIP thing */
                CHECK(clipcl_geolocate(m_st, dummy, 4, 4, 3, 12, 5, top, err,
                                       sizeof err) == CLIPCL_ERR_UNSUPPORTED);

                if (gdal_decode(nag, &kauai, err, sizeof err) != 0) {
                    fprintf(stderr, "FAIL: %s\n", err);
                    return 1;
                }
                /* image embedding against the golden */
                emb = malloc(EMB_W * sizeof(float));
                CHECK_MSG(clipcl_image_embed(m_st, kauai.data, kauai.w, kauai.h,
                                             kauai.nb, kauai.w * kauai.nb, emb,
                                             err, sizeof err) == CLIPCL_OK,
                          "streetclip image_embed: %s", err);
                snprintf(path, sizeof path,
                         GOLDEN_DIR "/streetclip_nagasaki_image_embedding.npy");
                if (npy_load(path, &ref, err, sizeof err) != 0 || !ref.is_f32 ||
                    ref.ndim != 2 || ref.shape[0] != 1 ||
                    ref.shape[1] != EMB_W) {
                    fprintf(stderr,
                            "FAIL: image_embedding golden: ndim %d, f32 %d "
                            "(%s)\n",
                            ref.ndim, ref.is_f32, err);
                    return 1;
                }
                c = clipcl_test_cosine(emb, (const float *)ref.data, EMB_W);
                CHECK_MSG(c >= 0.9999, "streetclip image cosine %.6f < 0.9999",
                          c);
                printf("  streetclip: nagasaki image cosine %.6f\n", c);
                npy_free(&ref);
                /* text embeddings against the golden */
                temb = malloc((size_t)N_NAGASAKI * EMB_W * sizeof(float));
                CHECK_MSG(clipcl_text_embed(m_st, labels_nagasaki, N_NAGASAKI,
                                            temb, err, sizeof err) == CLIPCL_OK,
                          "streetclip text_embed: %s", err);
                snprintf(path, sizeof path,
                         GOLDEN_DIR "/streetclip_nagasaki_text_embeddings.npy");
                if (npy_load(path, &ref, err, sizeof err) != 0 || !ref.is_f32 ||
                    ref.ndim != 2 || ref.shape[0] != N_NAGASAKI ||
                    ref.shape[1] != EMB_W) {
                    fprintf(stderr, "FAIL: text_embeddings golden: %s\n", err);
                    return 1;
                }
                for (i = 0; i < N_NAGASAKI; i++) {
                    c = clipcl_test_cosine(
                        temb + (size_t)i * EMB_W,
                        (const float *)ref.data + (size_t)i * EMB_W, EMB_W);
                    CHECK_MSG(c >= 0.9999,
                              "streetclip text [%d] cosine %.6f < 0.9999", i,
                              c);
                }
                npy_free(&ref);
                /* the rank: order identical, probabilities within 1e-3 */
                snprintf(path, sizeof path,
                         GOLDEN_DIR "/streetclip_nagasaki_rank_idx.npy");
                if (npy_load(path, &ridx, err, sizeof err) != 0 ||
                    !ridx.is_i8 || ridx.ndim != 2 || ridx.shape[0] != 1 ||
                    ridx.shape[1] != N_NAGASAKI) {
                    fprintf(stderr, "FAIL: rank_idx golden: %s\n", err);
                    return 1;
                }
                snprintf(path, sizeof path,
                         GOLDEN_DIR "/streetclip_nagasaki_rank_prob.npy");
                if (npy_load(path, &rprob, err, sizeof err) != 0 ||
                    !rprob.is_f32 || rprob.ndim != 2 || rprob.shape[0] != 1 ||
                    rprob.shape[1] != N_NAGASAKI) {
                    fprintf(stderr, "FAIL: rank_prob golden: %s\n", err);
                    return 1;
                }
                CHECK_MSG(clipcl_rank(m_st, kauai.data, kauai.w, kauai.h,
                                      kauai.nb, kauai.w * kauai.nb,
                                      labels_nagasaki, N_NAGASAKI, order, probs,
                                      err, sizeof err) == CLIPCL_OK,
                          "streetclip rank: %s", err);
                for (j = 0; j < N_NAGASAKI; j++)
                    CHECK_MSG(
                        order[j] ==
                            (int)((const int64_t *)ridx.data)[(size_t)j],
                        "rank position %d is label %d, want %lld", j, order[j],
                        (long long)((const int64_t *)ridx.data)[(size_t)j]);
                worst = 0.0;
                for (j = 0; j < N_NAGASAKI; j++) {
                    /* both sides are rank-aligned */
                    dp = fabs((double)probs[j] -
                              (double)((const float *)rprob.data)[(size_t)j]);
                    if (dp > worst)
                        worst = dp;
                }
                CHECK_MSG(worst <= 1e-3, "streetclip rank |dp| %.3g > 1e-3",
                          worst);
                printf("  streetclip: nagasaki rank order identical, "
                       "|dp| <= %.1g\n",
                       worst);
                npy_free(&ridx);
                npy_free(&rprob);
                photo_free(&kauai);
            }
        }
    }

    /* ---- offline fetch ---------------------------------------------- */
    {
        clipcl_fetch_options fo;
        char empty[128];

        memset(&fo, 0, sizeof fo);
        fo.offline = 1;
        if (have_clip)
            CHECK_MSG(clipcl_models_fetch(NULL, CLIPCL_CLIP_L14, NULL, &fo, err,
                                          sizeof err) == CLIPCL_OK,
                      "offline fetch of a present model: %s", err);
        snprintf(empty, sizeof empty, "%s/empty", tmpdir);
        mkdir(empty, 0700);
        CHECK_MSG(clipcl_models_fetch(NULL, CLIPCL_CLIP_L14, empty, &fo, err,
                                      sizeof err) == CLIPCL_ERR_IO,
                  "offline fetch of an empty root succeeded");
        CHECK_MSG(strstr(err, "missing") != NULL, "fetch error: <%s>", err);
    }

    /* ---- cleanup ---------------------------------------------------- */
    clipcl_model_free(m_clip);
    clipcl_model_free(m_geo);
    clipcl_model_free(m_st);
    clipcl_ctx_destroy(ctx);
    free(emb);
    free(temb);
    clipcl_model_free(NULL); /* must not crash */
    clipcl_ctx_destroy(NULL);
    return clipcl_test_done("test_api");
}