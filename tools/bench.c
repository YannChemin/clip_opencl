/*
 * MODULE:     clipcl-bench
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    P9 performance harness: time each public-API stage for one
 *             configuration (device substring, profile, precision) and
 *             print one TSV line per stage: stage, platform, device,
 *             profile, precision, iters, median and best wall seconds,
 *             GFLOP per iteration and the achieved GFLOP/s, model load
 *             seconds. A thin layer over the public API only (like the
 *             CLI); no GDAL, images are a deterministic synthetic photo
 *             (throughput does not depend on pixels, preprocessing does
 *             depend on the size, fixed here at 512 x 504 like Kauai).
 *             --kernel-profile turns on CLIPCL_PROFILE_KERNELS and the
 *             per-kernel table goes to stderr at the end.
 *
 * GFLOP per stage (TODO §2/§3): vision 224 ~160, vision 336 ~350; the
 * text tower is 123 M weights x 77 positions x n texts x 2; geolocate is
 * vision plus ~0.1 GFLOP of heads and gallery GEMM (ignored); locenc is
 * 3 capsules x (512*1024 + 2*1024*1024 + 1024*512) MACs x 2 per point.
 *
 * SPDX-License-Identifier: Unlicense
 */

#define _POSIX_C_SOURCE 200809L /* clock_gettime, setenv. */

#include <clipcl.h>

#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define IMG_W 512
#define IMG_H 504

static const char *prompts[5] = {"a photo of a street", "a photo of a beach",
                                 "a photo of a mountain", "Paris, France",
                                 "New York City, United States"};

enum stage_id {
    ST_IMAGE224,
    ST_IMAGE336,
    ST_TEXT5,
    ST_GEOLOCATE,
    ST_LOCENC,
    N_STAGES
};

static const struct {
    const char *name;
    clipcl_model_kind kind;
    double gflops; /* per iteration */
    const char *what;
} stages[N_STAGES] = {
    {"image224", CLIPCL_CLIP_L14, 160.0, "clip image embedding, 224 px"},
    {"image336", CLIPCL_STREETCLIP, 350.0, "streetclip image embedding, 336"},
    {"text5", CLIPCL_CLIP_L14, 2.0 * 123e6 * 77.0 * 5.0 / 1e9,
     "clip text embeddings, 5 prompts"},
    {"geolocate", CLIPCL_GEOCLIP, 160.1,
     "geoclip top-5 (vision + heads + 100k)"},
    {"locenc", CLIPCL_GEOCLIP, 37.75, "gallery build, fresh 2000-point CSV"},
};

/* Deterministic fill: no rand() state, no libm. */
static unsigned bench_next(unsigned *s)
{
    *s = *s * 1103515245u + 12345u;
    return *s;
}

static double now_s(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int cmp_d(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;

    return x < y ? -1 : x > y;
}

/* --stages: timestamp every progress callback (model load, gallery
 * build, the download-free runs). */
static double stage_t0;
static void stage_progress(void *user, double fraction, const char *stage)
{
    (void)user;
    fprintf(stderr, "stage %6.1f%%  %7.3f s  %s\n", fraction,
            now_s() - stage_t0, stage ? stage : "");
}

/* A sealed models root of symlinks so the locenc stage's fresh CSVs
 * write their gallery caches into a tmp folder and never touch ~/models. */
static char sealed_dir[512];

static void sealed_cleanup(void)
{
    char nested[600];
    DIR *d;
    struct dirent *de;

    if (!sealed_dir[0])
        return;
    d = opendir(sealed_dir);
    if (d) {
        while ((de = readdir(d)))
            if (strcmp(de->d_name, ".") && strcmp(de->d_name, ".."))
                unlinkat(dirfd(d), de->d_name, 0); /* files and links */
        closedir(d);
    }
    /* The loop above cannot remove a subdirectory (unlinkat flags 0 on a
     * dir is EISDIR), and the nested CLIP tower dir holds the
     * model.safetensors symlink, so drop that first; otherwise both rmdir
     * fail and the whole sealed dir litters the working tree. */
    snprintf(nested, sizeof nested,
             "%s/clip-vit-large-patch14/model.safetensors", sealed_dir);
    unlink(nested);
    snprintf(nested, sizeof nested, "%s/clip-vit-large-patch14", sealed_dir);
    rmdir(nested);
    rmdir(sealed_dir);
    sealed_dir[0] = '\0';
}

static int link_into(const char *src, const char *dst, char *err, size_t errsz)
{
    if (symlink(src, dst) != 0) {
        /* %.900s: gcc knows the message cannot overflow the caller's
         * buffer this way. */
        snprintf(err, errsz, "symlink %.900s: %s", dst, strerror(errno));
        return -1;
    }
    return 0;
}

static int sealed_model_dir(char *out, size_t outsz, char *err, size_t errsz)
{
    static const char *files[] = {
        "image_encoder_mlp_weights.pth", "location_encoder_weights.pth",
        "logit_scale_weights.pth", "coordinates_100K.csv", NULL};
    char real[2048], nested[600], src[2200], dst[2200];
    int i;

    if (clipcl_model_dir(CLIPCL_GEOCLIP, NULL, real, sizeof real) != 0) {
        snprintf(err, errsz, "cannot resolve the geoclip folder");
        return -1;
    }
    snprintf(sealed_dir, sizeof sealed_dir, "./clipcl-bench-%ld",
             (long)getpid());
    if (mkdir(sealed_dir, 0700) != 0 && errno != EEXIST) {
        snprintf(err, errsz, "mkdir %s: %s", sealed_dir, strerror(errno));
        sealed_dir[0] = '\0';
        return -1;
    }
    atexit(sealed_cleanup);
    snprintf(nested, sizeof nested, "%s/clip-vit-large-patch14", sealed_dir);
    if (mkdir(nested, 0700) != 0 && errno != EEXIST) {
        snprintf(err, errsz, "mkdir %s: %s", nested, strerror(errno));
        return -1;
    }
    for (i = 0; files[i]; i++) {
        snprintf(src, sizeof src, "%s/%s", real, files[i]);
        snprintf(dst, sizeof dst, "%s/%s", sealed_dir, files[i]);
        if (link_into(src, dst, err, errsz) != 0)
            return -1;
    }
    /* the nested CLIP tower a geoclip model also loads */
    snprintf(src, sizeof src, "%s/clip-vit-large-patch14/model.safetensors",
             real);
    snprintf(dst, sizeof dst, "%s/model.safetensors", nested);
    if (link_into(src, dst, err, errsz) != 0)
        return -1;
    snprintf(out, outsz, "%s", sealed_dir);
    return 0;
}

/* A fresh pseudo-random "LAT,LON" CSV (seed changes each call: a new
 * hash, a real encode, no cache). */
static int write_csv(const char *path, int n, unsigned seed)
{
    FILE *f = fopen(path, "w");
    unsigned s = seed;
    int i;

    if (!f)
        return -1;
    fputs("LAT,LON\n", f);
    for (i = 0; i < n; i++)
        fprintf(f, "%.6f,%.6f\n",
                (double)(bench_next(&s) % 180000000u) / 1e6 - 90.0,
                (double)(bench_next(&s) % 360000000u) / 1e6 - 180.0);
    fclose(f);
    return 0;
}

int main(int argc, char **argv)
{
    const char *device = NULL, *profile = "auto", *precision = "fp32";
    const char *want = "all";
    int iters = 5, warmup = 1, i, s, rc = 0;
    int kernel_profile = 0, stages_log = 0;
    char err[1024];
    double *t;

    for (i = 1; i < argc; i++) {
        const char *a = argv[i];

        if (!strcmp(a, "--device") && i + 1 < argc)
            device = argv[++i];
        else if (!strcmp(a, "--profile") && i + 1 < argc)
            profile = argv[++i];
        else if (!strcmp(a, "--precision") && i + 1 < argc)
            precision = argv[++i];
        else if (!strcmp(a, "--stage") && i + 1 < argc)
            want = argv[++i];
        else if (!strcmp(a, "--iters") && i + 1 < argc)
            iters = atoi(argv[++i]);
        else if (!strcmp(a, "--warmup") && i + 1 < argc)
            warmup = atoi(argv[++i]);
        else if (!strcmp(a, "--kernel-profile"))
            kernel_profile = 1;
        else if (!strcmp(a, "--stages"))
            stages_log = 1;
        else {
            fprintf(stderr, "usage: clipcl-bench [--device S] [--profile P] "
                            "[--precision P] [--stage NAME|all]\n"
                            "                    [--iters N] [--warmup N] "
                            "[--kernel-profile] [--stages]\n");
            return 2;
        }
    }
    if (iters < 1)
        iters = 1;
    t = malloc(sizeof(double) * (size_t)iters);
    if (!t) {
        fprintf(stderr, "clipcl-bench: out of memory\n");
        return 1;
    }
    if (kernel_profile)
        setenv("CLIPCL_PROFILE_KERNELS", "1", 1);

    if (clipcl_abi_version() != CLIPCL_ABI_VERSION) {
        fprintf(stderr, "clipcl-bench: ABI mismatch\n");
        return 1;
    }
    {
        clipcl_ctx_options co;
        clipcl_ctx *ctx;
        clipcl_model *m;
        unsigned char *img;
        unsigned sseed = 12345u;
        int run[N_STAGES];

        clipcl_ctx_options_default(&co);
        co.device = device;
        co.profile = (clipcl_profile)clipcl_profile_parse(profile);
        co.precision = (clipcl_precision)clipcl_precision_parse(precision);
        if (co.profile < 0 || co.precision < 0) {
            fprintf(stderr, "clipcl-bench: bad profile or precision\n");
            return 2;
        }
        if (stages_log) {
            stage_t0 = now_s();
            co.progress = stage_progress;
        }
        ctx = clipcl_ctx_create(&co, err, sizeof err);
        if (!ctx) {
            fprintf(stderr, "clipcl-bench: %s\n", err);
            return 1;
        }
        for (s = 0; s < N_STAGES; s++)
            run[s] = !strcmp(want, "all") || !strcmp(want, stages[s].name);

        /* One synthetic photo for every image stage. */
        img = malloc((size_t)IMG_W * IMG_H * 3);
        if (!img) {
            fprintf(stderr, "clipcl-bench: out of memory\n");
            return 1;
        }
        for (i = 0; i < IMG_W * IMG_H * 3; i++)
            img[i] = (unsigned char)(bench_next(&sseed) >> 16);

        for (s = 0; s < N_STAGES; s++) {
            double t_load, t0load, med, best;
            float emb[768];
            float temb[5][768];
            clipcl_geo_pred top[5];
            int bad = 0, it;

            if (!run[s])
                continue;
            m = NULL;
            t0load = now_s();
            if (s == ST_LOCENC) {
                char dir[512];

                if (sealed_model_dir(dir, sizeof dir, err, sizeof err) != 0) {
                    fprintf(stderr, "clipcl-bench: %s\n", err);
                    rc = 1;
                    continue;
                }
                m = clipcl_model_load(ctx, stages[s].kind, dir, err,
                                      sizeof err);
            }
            else
                m = clipcl_model_load(ctx, stages[s].kind, NULL, err,
                                      sizeof err);
            t_load = now_s() - t0load;
            if (!m) {
                fprintf(stderr, "clipcl-bench: %s: %s\n", stages[s].name, err);
                rc = 1;
                continue;
            }
            for (it = 0; it < warmup + iters; it++) {
                double t0 = now_s();
                int ok = 1;

                if (s == ST_IMAGE224 || s == ST_IMAGE336)
                    ok = clipcl_image_embed(m, img, IMG_W, IMG_H, 3, IMG_W * 3,
                                            emb, err, sizeof err) == 0;
                else if (s == ST_TEXT5)
                    ok = clipcl_text_embed(m, prompts, 5, temb[0], err,
                                           sizeof err) == 0;
                else if (s == ST_GEOLOCATE) {
                    /* the first (warmup) call also builds or reads back
                     * the cached default gallery; the timed iterations
                     * then only score against it. */
                    if (it == 0)
                        ok =
                            clipcl_gallery_build(m, NULL, err, sizeof err) == 0;
                    if (ok)
                        ok =
                            clipcl_geolocate(m, img, IMG_W, IMG_H, 3, IMG_W * 3,
                                             5, top, err, sizeof err) == 0;
                }
                else { /* ST_LOCENC: a fresh CSV per timed iteration */
                    char csv[600];

                    snprintf(csv, sizeof csv, "./clipcl-bench-%ld-%d.csv",
                             (long)getpid(), it);
                    if (write_csv(csv, 2000,
                                  (unsigned)getpid() * 977u + (unsigned)it) !=
                        0)
                        ok = 0;
                    if (ok)
                        ok = clipcl_gallery_build(m, csv, err, sizeof err) == 0;
                    remove(csv);
                }
                if (!ok) {
                    fprintf(stderr, "clipcl-bench: %s iter %d: %s\n",
                            stages[s].name, it, err);
                    bad = 1;
                    break;
                }
                if (it >= warmup)
                    t[it - warmup] = now_s() - t0;
            }
            if (bad) {
                rc = 1;
                clipcl_model_free(m);
                continue;
            }
            qsort(t, (size_t)iters, sizeof(double), cmp_d);
            med = t[iters / 2];
            best = t[0];
            printf("%s\t%s\t%s\t%s\t%s\t%d\t%.4f\t%.4f\t%.2f\t%.1f\t%.2f\n",
                   stages[s].name, clipcl_ctx_platform_name(ctx),
                   clipcl_ctx_device_name(ctx),
                   clipcl_profile_name(clipcl_ctx_profile(ctx)), precision,
                   iters, med, best, stages[s].gflops, stages[s].gflops / med,
                   t_load);
            clipcl_model_free(m);
        }
        if (kernel_profile)
            clipcl_print_profile(ctx);
        free(img);
        clipcl_ctx_destroy(ctx);
    }
    free(t);
    return rc;
}