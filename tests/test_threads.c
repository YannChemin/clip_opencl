/* SPDX-License-Identifier: Unlicense
 * test_threads.c — concurrent calls against the same calls made alone.
 *
 * clipcl 0.1.0 shared kernel objects and scratch buffers between threads
 * without a lock, and returned well-formed but wrong results. Here
 * NTHREADS threads start each round together, each with its own photo:
 *  - rank, image and text embeddings on one CLIP model;
 *  - rank on two models of one context;
 *  - geolocate on one GeoCLIP model;
 *  - rank on one StreetCLIP model (optional weights).
 * Then the context is destroyed before its last model.
 * The photos are synthetic, so no decoder is needed. Skips (exit 77)
 * without the CLIP weights or a device.
 */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <clipcl.h>

#include "test_util.h"

#define NTHREADS 4
#define ROUNDS 2
#define SIDE 256
#define EMB_W 768
#define NLAB 5
#define TOPK 5
#define TOL 1e-4

static const char *const labels[NLAB] = {
    "a red wall", "a chessboard", "green stripes", "a blue sky", "noise"};

enum op { OP_RANK, OP_IMAGE, OP_TEXT, OP_GEO };

struct job {
    clipcl_model *m;
    enum op op;
    int id;
    pthread_barrier_t *start;
    float ref[EMB_W];
    int wrong;
};

static unsigned char photos[NTHREADS][SIDE * SIDE * 3];

/* Four photos that CLIP tells apart: a red gradient, a chessboard, green
 * stripes and noise. */
static void make_photos(void)
{
    unsigned seed = 1;
    int i, x, y, c;

    for (i = 0; i < NTHREADS; i++)
        for (y = 0; y < SIDE; y++)
            for (x = 0; x < SIDE; x++) {
                unsigned char *p = &photos[i][3 * (y * SIDE + x)];

                for (c = 0; c < 3; c++) {
                    seed = seed * 1103515245u + 12345u;
                    if (i == 0)
                        p[c] = c == 0 ? 128 + y / 2 : 20;
                    else if (i == 1)
                        p[c] = ((x / 32 + y / 32) & 1) ? 255 : 0;
                    else if (i == 2)
                        p[c] = (c == 1 && (x / 16) & 1) ? 220 : 40;
                    else
                        p[c] = (seed >> 16) & 255;
                }
            }
}

/* One call, its result as a plain vector; returns the clipcl status. */
static int call(const struct job *j, float *out)
{
    const unsigned char *rgb = photos[j->id];
    char err[512] = "";
    int rc = 0, i;

    memset(out, 0, EMB_W * sizeof(float));
    switch (j->op) {
    case OP_RANK: {
        int order[NLAB];
        float probs[NLAB];

        rc = clipcl_rank(j->m, rgb, SIDE, SIDE, 3, SIDE * 3, labels, NLAB,
                         order, probs, err, sizeof(err));
        for (i = 0; rc == 0 && i < NLAB; i++)
            out[order[i]] = probs[i];
        break;
    }
    case OP_IMAGE:
        rc = clipcl_image_embed(j->m, rgb, SIDE, SIDE, 3, SIDE * 3, out, err,
                                sizeof(err));
        break;
    case OP_TEXT:
        rc = clipcl_text_embed(j->m, &labels[j->id], 1, out, err, sizeof(err));
        break;
    case OP_GEO: {
        clipcl_geo_pred top[TOPK];

        rc = clipcl_geolocate(j->m, rgb, SIDE, SIDE, 3, SIDE * 3, TOPK, top,
                              err, sizeof(err));
        for (i = 0; rc == 0 && i < TOPK; i++) {
            out[3 * i] = top[i].lat;
            out[3 * i + 1] = top[i].lon;
            out[3 * i + 2] = top[i].prob;
        }
        break;
    }
    }
    if (rc != 0)
        fprintf(stderr, "thread %d: %s\n", j->id, err);
    return rc;
}

static int same(const float *a, const float *b)
{
    int i;

    for (i = 0; i < EMB_W; i++)
        if (!(fabsf(a[i] - b[i]) <= TOL * fmaxf(1.0f, fabsf(b[i]))))
            return 0;
    return 1;
}

static void *worker(void *arg)
{
    struct job *j = arg;
    float out[EMB_W];
    int r;

    for (r = 0; r < ROUNDS; r++) {
        pthread_barrier_wait(j->start);
        if (call(j, out) != 0 || !same(out, j->ref))
            j->wrong++;
    }
    return NULL;
}

/* Thread i works on model a (even i) or b (odd i). */
static void race(const char *what, clipcl_model *a, clipcl_model *b, enum op op)
{
    static struct job jobs[NTHREADS];
    pthread_t th[NTHREADS];
    pthread_barrier_t start;
    int i, k;

    pthread_barrier_init(&start, NULL, NTHREADS);
    for (i = 0; i < NTHREADS; i++) {
        jobs[i].m = (i & 1) ? b : a;
        jobs[i].op = op;
        jobs[i].id = i;
        jobs[i].start = &start;
        jobs[i].wrong = 0;
        CHECK_MSG(call(&jobs[i], jobs[i].ref) == 0, "%s alone", what);
        /* The answers must differ, or a mix-up would go unseen. */
        for (k = 0; k < i; k++)
            CHECK_MSG(!same(jobs[i].ref, jobs[k].ref), "%s: %d and %d", what, i,
                      k);
    }
    for (i = 0; i < NTHREADS; i++)
        if (pthread_create(&th[i], NULL, worker, &jobs[i]) != 0) {
            fprintf(stderr, "pthread_create failed\n");
            exit(1);
        }
    for (i = 0; i < NTHREADS; i++) {
        pthread_join(th[i], NULL);
        CHECK_MSG(jobs[i].wrong == 0, "%s: thread %d: %d of %d wrong", what, i,
                  jobs[i].wrong, ROUNDS);
    }
    pthread_barrier_destroy(&start);
    printf("%s: done\n", what);
    fflush(stdout);
}

static int have(clipcl_model_kind kind)
{
    int missing = 1;

    return clipcl_models_present(kind, NULL, NULL, &missing) == 0 &&
           missing == 0;
}

static clipcl_model *load(clipcl_ctx *ctx, clipcl_model_kind kind)
{
    char err[512] = "";
    clipcl_model *m = clipcl_model_load(ctx, kind, NULL, err, sizeof(err));

    if (!m) {
        fprintf(stderr, "%s\n", err);
        exit(1);
    }
    return m;
}

int main(void)
{
    char err[512] = "";
    clipcl_ctx *ctx;
    clipcl_model *a, *b;

    if (!have(CLIPCL_CLIP_L14))
        TEST_SKIP("no CLIP weights");
    ctx = clipcl_ctx_create(NULL, err, sizeof(err));
    if (!ctx)
        TEST_SKIP(err);
    make_photos();

    a = load(ctx, CLIPCL_CLIP_L14);
    race("clip rank", a, a, OP_RANK);
    race("clip image_embed", a, a, OP_IMAGE);
    race("clip text_embed", a, a, OP_TEXT);
    b = load(ctx, CLIPCL_CLIP_L14);
    race("clip rank, two models of one context", a, b, OP_RANK);
    clipcl_model_free(b);
    clipcl_ctx_destroy(ctx); /* Before its model, which stays usable. */
    race("clip text_embed, context destroyed", a, a, OP_TEXT);
    clipcl_model_free(a);
    ctx = clipcl_ctx_create(NULL, err, sizeof(err));
    CHECK_MSG(ctx != NULL, "%s", err);
    if (!ctx)
        return clipcl_test_done("test_threads");

    if (have(CLIPCL_GEOCLIP)) {
        a = load(ctx, CLIPCL_GEOCLIP);
        race("geoclip geolocate", a, a, OP_GEO);
        clipcl_model_free(a);
    }
    if (have(CLIPCL_STREETCLIP)) {
        a = load(ctx, CLIPCL_STREETCLIP);
        race("streetclip rank", a, a, OP_RANK);
        clipcl_model_free(a);
    }
    clipcl_ctx_destroy(ctx);
    return clipcl_test_done("test_threads");
}
