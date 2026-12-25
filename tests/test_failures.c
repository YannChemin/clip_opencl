/* SPDX-License-Identifier: Unlicense
 * test_failures.c — OpenCL failures injected into the public calls.
 *
 * This program defines clCreateContext, clCreateBuffer,
 * clEnqueueNDRangeKernel, clEnqueueMapBuffer and clReleaseMemObject: they
 * take precedence over the ICD loader's, make the n-th call fail on
 * request, and count the live buffers. After each failure:
 *  - the call returns an error that says to relaunch the analysis (0.1.0
 *    aborted the process);
 *  - no buffer of the failed call is left on the device;
 *  - the same call, made again from another thread, gives the result it
 *    gave before the failure.
 * Skips (exit 77) without the CLIP weights or a device.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <clipcl.h>

#include "test_util.h"

#define SIDE 256
#define EMB_W 768
#define NLAB 3
#define TOPK 5

enum fault { F_CONTEXT, F_BUFFER, F_KERNEL, F_MAP, N_FAULTS };

static const char *const fault_name[N_FAULTS] = {
    "clCreateContext", "clCreateBuffer", "clEnqueueNDRangeKernel",
    "clEnqueueMapBuffer"};
static long countdown[N_FAULTS]; /* 1: the next call fails; 0: none does. */
static long live;                /* Buffers created and not released. */

static int fails(enum fault f) { return countdown[f] && --countdown[f] == 0; }

#define NEXT(fn)                                                               \
    static __typeof__(fn) *next;                                               \
    if (!next)                                                                 \
    next = (__typeof__(fn) *)dlsym(RTLD_NEXT, #fn)

cl_context clCreateContext(const cl_context_properties *p, cl_uint n,
                           const cl_device_id *d,
                           void(CL_CALLBACK *cb)(const char *, const void *,
                                                 size_t, void *),
                           void *user, cl_int *err)
{
    NEXT(clCreateContext);
    if (fails(F_CONTEXT)) {
        *err = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    return next(p, n, d, cb, user, err);
}

cl_mem clCreateBuffer(cl_context c, cl_mem_flags f, size_t n, void *host,
                      cl_int *err)
{
    cl_mem m;

    NEXT(clCreateBuffer);
    if (fails(F_BUFFER)) {
        *err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
        return NULL;
    }
    m = next(c, f, n, host, err);
    live += m != NULL;
    return m;
}

cl_int clReleaseMemObject(cl_mem m)
{
    NEXT(clReleaseMemObject);
    live--;
    return next(m);
}

cl_int clEnqueueNDRangeKernel(cl_command_queue q, cl_kernel k, cl_uint dim,
                              const size_t *off, const size_t *g,
                              const size_t *l, cl_uint n, const cl_event *w,
                              cl_event *e)
{
    NEXT(clEnqueueNDRangeKernel);
    if (fails(F_KERNEL))
        return CL_OUT_OF_RESOURCES;
    return next(q, k, dim, off, g, l, n, w, e);
}

void *clEnqueueMapBuffer(cl_command_queue q, cl_mem m, cl_bool block,
                         cl_map_flags f, size_t off, size_t size, cl_uint n,
                         const cl_event *w, cl_event *e, cl_int *err)
{
    NEXT(clEnqueueMapBuffer);
    if (fails(F_MAP)) {
        *err = CL_OUT_OF_RESOURCES;
        return NULL;
    }
    return next(q, m, block, f, off, size, n, w, e, err);
}

enum op { OP_RANK, OP_IMAGE, OP_TEXT, OP_GEO };

static const char *const op_name[] = {"rank", "image_embed", "text_embed",
                                      "geolocate"};
static const char *const labels[NLAB] = {"a red wall", "a chessboard", "noise"};
static unsigned char photo[SIDE * SIDE * 3];

struct job {
    clipcl_model *m;
    enum op op;
    float out[EMB_W];
    char err[512];
    int rc;
};

static void *call(void *arg)
{
    struct job *j = arg;
    int i;

    memset(j->out, 0, sizeof(j->out));
    j->err[0] = '\0';
    if (j->op == OP_RANK) {
        int order[NLAB] = {0};
        float probs[NLAB] = {0};

        j->rc = clipcl_rank(j->m, photo, SIDE, SIDE, 3, SIDE * 3, labels, NLAB,
                            order, probs, j->err, sizeof(j->err));
        for (i = 0; j->rc == 0 && i < NLAB; i++)
            j->out[order[i]] = probs[i];
    }
    else if (j->op == OP_IMAGE)
        j->rc = clipcl_image_embed(j->m, photo, SIDE, SIDE, 3, SIDE * 3, j->out,
                                   j->err, sizeof(j->err));
    else if (j->op == OP_TEXT)
        j->rc =
            clipcl_text_embed(j->m, labels, 1, j->out, j->err, sizeof(j->err));
    else {
        clipcl_geo_pred top[TOPK];

        j->rc = clipcl_geolocate(j->m, photo, SIDE, SIDE, 3, SIDE * 3, TOPK,
                                 top, j->err, sizeof(j->err));
        for (i = 0; j->rc == 0 && i < TOPK; i++) {
            j->out[3 * i] = top[i].lat;
            j->out[3 * i + 1] = top[i].lon;
            j->out[3 * i + 2] = top[i].prob;
        }
    }
    return NULL;
}

/* Break the n-th call of f during op, for n = 1, 4, 13, ... while op makes
 * that many of them. */
static void inject(clipcl_model *m, enum op op, enum fault f)
{
    static struct job ref, got;
    long n, before;
    int tried = 0;

    ref.m = got.m = m;
    ref.op = got.op = op;
    call(&ref);
    CHECK_MSG(ref.rc == 0, "%s: %s", op_name[op], ref.err);
    before = live;
    for (n = 1;; n = 3 * n + 1) {
        pthread_t th;

        countdown[f] = n;
        call(&got);
        if (countdown[f]) { /* Fewer than n calls: nothing was broken. */
            countdown[f] = 0;
            break;
        }
        tried++;
        CHECK_MSG(got.rc == CLIPCL_ERR_BACKEND || got.rc == CLIPCL_ERR_OOM,
                  "%s, %s %ld: status %d", op_name[op], fault_name[f], n,
                  got.rc);
        CHECK_MSG(strstr(got.err, "relaunch the analysis") != NULL,
                  "%s, %s %ld: <%s>", op_name[op], fault_name[f], n, got.err);
        CHECK_MSG(live <= before, "%s, %s %ld: %ld buffers left", op_name[op],
                  fault_name[f], n, live - before);
        if (tried == 1)
            printf("%s\n", got.err);
        /* Relaunched from another thread: the lock must be free. */
        if (pthread_create(&th, NULL, call, &got) != 0)
            exit(1);
        pthread_join(th, NULL);
        CHECK_MSG(got.rc == 0, "%s, %s %ld, relaunched: %s", op_name[op],
                  fault_name[f], n, got.err);
        CHECK_MSG(memcmp(got.out, ref.out, sizeof(ref.out)) == 0,
                  "%s, %s %ld, relaunched: another result", op_name[op],
                  fault_name[f], n);
        /* Fewer is fine: buffers another call had cached were dropped. */
        CHECK_MSG(live <= before, "%s, %s %ld, relaunched: %ld buffers left",
                  op_name[op], fault_name[f], n, live - before);
    }
    /* Mapped transfers are used on cpu and igpu devices only. */
    CHECK_MSG(tried > 0 || f == F_MAP || (f == F_BUFFER && op == OP_IMAGE),
              "%s, %s: nothing broken", op_name[op], fault_name[f]);
    fflush(stdout);
}

static void inject_all(clipcl_model *m, enum op op)
{
    inject(m, op, F_BUFFER);
    inject(m, op, F_KERNEL);
    inject(m, op, F_MAP);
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

/* A load broken at its n-th buffer leaves nothing on the device. */
static void inject_load(clipcl_ctx *ctx, clipcl_model_kind kind, long n)
{
    char err[512] = "";
    long before = live;
    clipcl_model *m;

    countdown[F_BUFFER] = n;
    m = clipcl_model_load(ctx, kind, NULL, err, sizeof(err));
    countdown[F_BUFFER] = 0;
    CHECK_MSG(m == NULL, "load %d, buffer %ld", kind, n);
    CHECK_MSG(strstr(err, "relaunch the analysis") != NULL, "load %d: <%s>",
              kind, err);
    /* On an eGPU the context keeps its one staging buffer. */
    CHECK_MSG(live <= before + 1, "load %d, buffer %ld: %ld buffers left", kind,
              n, live - before);
    clipcl_model_free(m);
}

int main(void)
{
    char err[512] = "";
    int missing = 1, i;
    clipcl_ctx *ctx;
    clipcl_model *m;

    if (clipcl_models_present(CLIPCL_CLIP_L14, NULL, NULL, &missing) != 0 ||
        missing)
        TEST_SKIP("no CLIP weights");
    ctx = clipcl_ctx_create(NULL, err, sizeof(err));
    if (!ctx)
        TEST_SKIP(err);
    for (i = 0; i < SIDE * SIDE * 3; i++)
        photo[i] = i % 3 == 0 ? 200 : 20;

    countdown[F_CONTEXT] = 1;
    CHECK(clipcl_ctx_create(NULL, err, sizeof(err)) == NULL);
    countdown[F_CONTEXT] = 0;
    CHECK_MSG(strstr(err, "relaunch the analysis") != NULL, "<%s>", err);

    inject_load(ctx, CLIPCL_CLIP_L14, 1);
    inject_load(ctx, CLIPCL_CLIP_L14, 200); /* A weight. */
    inject_load(ctx, CLIPCL_CLIP_L14, 394); /* A vision activation. */
    m = load(ctx, CLIPCL_CLIP_L14);
    inject_all(m, OP_RANK);
    inject_all(m, OP_IMAGE);
    inject_all(m, OP_TEXT);
    clipcl_model_free(m);
    CHECK_MSG(live <= 1, "%ld buffers left", live); /* The context's scratch. */

    if (clipcl_models_present(CLIPCL_GEOCLIP, NULL, NULL, &missing) == 0 &&
        !missing) {
        struct job j = {.op = OP_GEO};

        m = load(ctx, CLIPCL_GEOCLIP);
        /* The first geolocate builds the gallery, then fails: the gallery
         * must survive (its buffer is the first of the call). */
        j.m = m;
        countdown[F_BUFFER] = 3;
        call(&j);
        CHECK_MSG(j.rc < 0 && countdown[F_BUFFER] == 0, "status %d", j.rc);
        countdown[F_BUFFER] = 0;
        inject_all(m, OP_GEO);
        clipcl_model_free(m);
    }
    clipcl_ctx_destroy(ctx);
    CHECK_MSG(live == 0, "%ld buffers left", live);
    return clipcl_test_done("test_failures");
}
