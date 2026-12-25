/* SPDX-License-Identifier: Unlicense
 * api.c — the public API of libclipcl (P8).
 *
 * The composition layer: a context owns the OpenCL backend and the ops
 * (device, kernels, profiling); a model owns one or more of the P4-P7
 * modules depending on its kind —
 *
 *   CLIPCL_CLIP_L14    the rank composition (streetclip.c) at 224 px:
 *                      vision + text + BPE + logit_scale,
 *   CLIPCL_STREETCLIP  the same at 336 px (StreetCLIP's bin),
 *   CLIPCL_GEOCLIP     vision@224 + the GeoCLIP heads + the GPS gallery.
 *
 * Nothing here is global: every handle hangs off the context, the
 * weights are resolved from the models root ($CLIPCL_MODELS or
 * $HOME/models) and the pinned registry, and fetching is a separate,
 * explicit call (clipcl_models_fetch, `clipcl fetch`) — model load never
 * touches the network. The library does not decode image files either:
 * callers hand over plain HWC 8-bit pixels (the CLI decodes with GDAL,
 * the Python module takes numpy arrays).
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "clipcl.h"

#include <pthread.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>

#include "compat.h"
#include "download.h"
#include "geoclip.h"
#include "ocl_backend.h"
#include "ops.h"
#include "preprocess.h"
#include "registry.h"
#include "streetclip.h"
#include "text.h"
#include "tokenizer.h"
#include "vision.h"

/* A custom gallery beyond this is refused rather than allocated blind
 * (200 000 points: 1.6 MB of host coordinates, 400 MB of device
 * features). The default gallery is 100 000. */
#define CLIPCL_GALLERY_MAX 200000

const char *clipcl_version(void) { return CLIPCL_VERSION; }

int clipcl_abi_version(void) { return CLIPCL_ABI_VERSION; }

/* ------------------------------------------------------------------------
 * Context. */

struct clipcl_ctx {
    /* Held by every public call that uses the device. The kernel objects
     * (whose arguments are set call by call), the patch-embed scratch
     * buffer, the registry of half-precision buffers and the staging
     * buffer belong to the context and are shared by all of its models,
     * and each model keeps one set of activation buffers: a lock per
     * model would not be enough. Recursive, so that a progress or log
     * callback may call the library. */
    pthread_mutex_t lock;
    /* The caller's handle plus one per model, under the lock: the device
     * is released with the last of them, so that a garbage collector may
     * destroy the context before its models. */
    int refs;
    unsigned long ncalls; /* Numbers the calls, see ocl_release_call. */
    struct ocl_backend ocl;
    struct ops ops;
    int verbose;
    clipcl_progress_fn progress;
    clipcl_log_fn log;
    void *user;
    char reason[128];
};

static void ctx_lock_init(clipcl_ctx *ctx)
{
    pthread_mutexattr_t attr;

    pthread_mutexattr_init(&attr);
    pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&ctx->lock, &attr);
    pthread_mutexattr_destroy(&attr);
}

/* ------------------------------------------------------------------------
 * Failures. The modules report an OpenCL or memory failure with
 * G_fatal_error, a longjmp to the innermost guard. Every public call that
 * can fail so sets one: the failure becomes an error for the caller, never
 * an abort of its process, and leaves the context and its models ready for
 * the same call to be made again. */

#define RELAUNCH                                                               \
    " - no result was produced: relaunch the analysis (if it fails again, "    \
    "restart the program)"

struct guard {
    jmp_buf jb;
    jmp_buf *outer;
    unsigned long outer_call;
};

/* Set after guard_begin: if (setjmp(g.jb) == 0) the call, else
 * guard_fail; then guard_end. ctx may be NULL. */
static void guard_begin(struct guard *g, clipcl_ctx *ctx)
{
    g->outer = clipcl_jmp;
    clipcl_jmp = &g->jb;
    if (ctx) {
        g->outer_call = ctx->ocl.call;
        ctx->ocl.call = ++ctx->ncalls;
    }
}

static void guard_end(struct guard *g, clipcl_ctx *ctx)
{
    clipcl_jmp = g->outer;
    if (ctx)
        ctx->ocl.call = g->outer_call;
}

/* Append the advice, cutting a message too long for the buffer. */
static void add_relaunch(char *err, size_t errsz)
{
    size_t n, need = sizeof(RELAUNCH);

    if (!err || errsz < need)
        return;
    n = strlen(err);
    if (n > errsz - need)
        n = errsz - need;
    memcpy(err + n, RELAUNCH, need);
}

/* Failures of the device or of memory, which a relaunch may cure; a
 * missing or corrupt file is not one. */
static int is_transient(const char *msg)
{
    return strncmp(msg, "OpenCL", 6) == 0 ||
           strncmp(msg, "out of memory", 13) == 0;
}

/* The fatal message into err; returns the status. */
static int guard_report(const char *what, char *err, size_t errsz)
{
    snprintf(err, errsz, "clipcl: %s failed: %s", what, clipcl_errbuf);
    if (!is_transient(clipcl_errbuf))
        return CLIPCL_ERR_FORMAT;
    add_relaunch(err, errsz);
    return strncmp(clipcl_errbuf, "OpenCL: allocating", 18) == 0 ||
                   strncmp(clipcl_errbuf, "out of memory", 13) == 0
               ? CLIPCL_ERR_OOM
               : CLIPCL_ERR_BACKEND;
}

void clipcl_ctx_options_default(clipcl_ctx_options *o)
{
    const char *env = getenv("CLIPCL_PROFILE");
    int p = CLIPCL_PROFILE_AUTO;

    memset(o, 0, sizeof(*o));
    if (env && *env) {
        p = clipcl_profile_parse(env);
        if (p < 0)
            p = CLIPCL_PROFILE_AUTO;
    }
    o->profile = (clipcl_profile)p;
}

static void ctx_unref(clipcl_ctx *ctx)
{
    int left;

    pthread_mutex_lock(&ctx->lock);
    left = --ctx->refs;
    pthread_mutex_unlock(&ctx->lock);
    if (left > 0)
        return;
    ops_free(&ctx->ops);
    ocl_free(&ctx->ocl);
    pthread_mutex_destroy(&ctx->lock);
    G_free(ctx);
}

static void ctx_fill(clipcl_ctx *ctx, const clipcl_ctx_options *oin, char *err,
                     size_t errsz, int *ok)
{
    clipcl_ctx_options dflt;
    const clipcl_ctx_options *o;
    const char *dev;
    const char *why = NULL;
    int arch;

    if (!oin) {
        clipcl_ctx_options_default(&dflt);
        o = &dflt;
    }
    else
        o = oin;
    dev = o->device && *o->device ? o->device : getenv("CLIPCL_DEVICE");
    ctx->verbose = o->verbose;
    ctx->progress = o->progress;
    ctx->log = o->log;
    ctx->user = o->user;

    switch (o->profile) {
    case CLIPCL_PROFILE_CPU:
        arch = OCL_ARCH_CPU;
        break;
    case CLIPCL_PROFILE_IGPU:
        arch = OCL_ARCH_IGPU;
        break;
    case CLIPCL_PROFILE_DGPU:
        arch = OCL_ARCH_DGPU;
        break;
    case CLIPCL_PROFILE_EGPU:
        arch = OCL_ARCH_EGPU;
        break;
    default:
        arch = -1; /* auto */
    }
    if (ocl_init(&ctx->ocl, dev, arch, o->precision == CLIPCL_PRECISION_FP16,
                 &why, err, errsz) != 0)
        return;
    snprintf(ctx->reason, sizeof(ctx->reason), "%s", why ? why : "");
    ops_init(&ctx->ops, &ctx->ocl);

    {
        char msg[1024];

        snprintf(msg, sizeof(msg), "device: %s [%s], profile %s (%s)",
                 ctx->ocl.device_name, ctx->ocl.platform_name,
                 ocl_arch_name(ctx->ocl.arch), ctx->reason);
        if (ctx->log)
            ctx->log(ctx->user, 1, msg);
        else if (ctx->verbose >= 1)
            fprintf(stderr, "clipcl: %s\n", msg);
    }
    *ok = 1;
}

clipcl_ctx *clipcl_ctx_create(const clipcl_ctx_options *oin, char *err,
                              size_t errsz)
{
    clipcl_ctx *volatile ctx = calloc(1, sizeof(*ctx));
    volatile int failed = 0;
    int ok = 0;
    struct guard g;

    if (!ctx) {
        snprintf(err, errsz, "clipcl: out of memory");
        add_relaunch(err, errsz);
        return NULL;
    }
    ctx_lock_init(ctx);
    ctx->refs = 1;
    guard_begin(&g, NULL);
    if (setjmp(g.jb) == 0)
        ctx_fill(ctx, oin, err, errsz, &ok);
    else {
        guard_report("opening the device", err, errsz);
        failed = 1;
    }
    guard_end(&g, NULL);
    if (failed || !ok) {
        ctx_unref(ctx);
        return NULL;
    }
    return ctx;
}

void clipcl_ctx_destroy(clipcl_ctx *ctx)
{
    if (ctx)
        ctx_unref(ctx);
}

const char *clipcl_ctx_device_name(const clipcl_ctx *ctx)
{
    return ctx ? ctx->ocl.device_name : NULL;
}

const char *clipcl_ctx_platform_name(const clipcl_ctx *ctx)
{
    return ctx ? ctx->ocl.platform_name : NULL;
}

clipcl_profile clipcl_ctx_profile(const clipcl_ctx *ctx)
{
    if (!ctx)
        return CLIPCL_PROFILE_AUTO;
    switch (ctx->ocl.arch) {
    case OCL_ARCH_CPU:
        return CLIPCL_PROFILE_CPU;
    case OCL_ARCH_IGPU:
        return CLIPCL_PROFILE_IGPU;
    case OCL_ARCH_DGPU:
        return CLIPCL_PROFILE_DGPU;
    case OCL_ARCH_EGPU:
        return CLIPCL_PROFILE_EGPU;
    }
    return CLIPCL_PROFILE_AUTO;
}

const char *clipcl_ctx_profile_reason(const clipcl_ctx *ctx)
{
    return ctx ? ctx->reason : NULL;
}

static const char *const profile_names[] = {"auto", "cpu", "igpu", "dgpu",
                                            "egpu"};

const char *clipcl_profile_name(clipcl_profile p)
{
    return (p >= CLIPCL_PROFILE_AUTO && p <= CLIPCL_PROFILE_EGPU)
               ? profile_names[p]
               : NULL;
}

int clipcl_profile_parse(const char *s)
{
    int i;

    if (!s)
        return -1;
    for (i = 0; i <= CLIPCL_PROFILE_EGPU; i++)
        if (strcasecmp(s, profile_names[i]) == 0)
            return i;
    return -1;
}

int clipcl_precision_parse(const char *s)
{
    if (!s)
        return -1;
    if (strcasecmp(s, "fp32") == 0)
        return CLIPCL_PRECISION_FP32;
    if (strcasecmp(s, "fp16") == 0)
        return CLIPCL_PRECISION_FP16;
    return -1;
}

const char *clipcl_model_kind_name(clipcl_model_kind kind)
{
    switch (kind) {
    case CLIPCL_CLIP_L14:
        return "clip";
    case CLIPCL_STREETCLIP:
        return "streetclip";
    case CLIPCL_GEOCLIP:
        return "geoclip";
    }
    return NULL;
}

static const char *dev_type_name(cl_device_type t)
{
    if (t & CL_DEVICE_TYPE_GPU)
        return "GPU";
    if (t & CL_DEVICE_TYPE_CPU)
        return "CPU";
    if (t & CL_DEVICE_TYPE_ACCELERATOR)
        return "accelerator";
    return "custom";
}

int clipcl_list_devices(FILE *out)
{
    cl_platform_id plats[16];
    cl_uint nplat = 0, i, j;
    cl_int e;

    if (!out)
        out = stdout;
    e = clGetPlatformIDs(16, plats, &nplat);
    if (e != CL_SUCCESS || nplat == 0) {
        fprintf(out, "no OpenCL platform found (%s)\n", ocl_errstr(e));
        return -1;
    }
    for (i = 0; i < nplat; i++) {
        char pname[256] = "?";
        cl_device_id devs[32];
        cl_uint ndev = 0;

        clGetPlatformInfo(plats[i], CL_PLATFORM_NAME, sizeof(pname), pname,
                          NULL);
        fprintf(out, "platform %u: %s\n", i, pname);
        if (clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_ALL, 32, devs, &ndev) !=
            CL_SUCCESS) {
            fprintf(out, "  no devices\n");
            continue;
        }
        for (j = 0; j < ndev; j++) {
            char dname[256] = "?";
            cl_device_type t = 0;
            cl_ulong mem = 0;
            const char *why = NULL;
            int arch;

            clGetDeviceInfo(devs[j], CL_DEVICE_NAME, sizeof(dname), dname,
                            NULL);
            clGetDeviceInfo(devs[j], CL_DEVICE_TYPE, sizeof(t), &t, NULL);
            clGetDeviceInfo(devs[j], CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(mem),
                            &mem, NULL);
            arch = ocl_detect_arch(devs[j], &why);
            fprintf(out, "  device %u.%u: %s [%s, %llu MiB] -> %s (%s)\n", i, j,
                    dname, dev_type_name(t), (unsigned long long)(mem >> 20),
                    ocl_arch_name(arch), why ? why : "");
        }
    }
    return 0;
}

void clipcl_print_profile(const clipcl_ctx *ctx)
{
    (void)ctx;
    ops_report();
}

/* Log through the callback when set, else on stderr per verbose. */
static void ctx_log(clipcl_ctx *ctx, int level, const char *fmt, ...)
{
    char buf[512];
    va_list ap;

    if (!ctx)
        return;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (ctx->log)
        ctx->log(ctx->user, level, buf);
    else if (ctx->verbose >= (level > 0 ? level : 1))
        fprintf(stderr, "clipcl: %s\n", buf);
}

static void ctx_progress(clipcl_ctx *ctx, double frac, const char *stage)
{
    if (ctx && ctx->progress)
        ctx->progress(ctx->user, frac, stage);
}

/* ------------------------------------------------------------------------
 * Weights: the models root, the per-kind folders, presence and fetch. */

int clipcl_default_models_dir(char *buf, size_t len)
{
    const char *env = getenv("CLIPCL_MODELS");
    const char *home = getenv("HOME");
    int n;

    if (env && *env)
        n = snprintf(buf, len, "%s", env);
    else
        n = snprintf(buf, len, "%s/models", home ? home : ".");
    return (n > 0 && (size_t)n < len) ? 0 : -1;
}

int clipcl_model_dir(clipcl_model_kind kind, const char *root, char *buf,
                     size_t len)
{
    char base[1024];
    int n;

    if (clipcl_model_kind_name(kind) == NULL)
        return -1;
    if (root && *root)
        snprintf(base, sizeof(base), "%s", root);
    else if (clipcl_default_models_dir(base, sizeof(base)) != 0)
        return -1;
    switch (kind) {
    case CLIPCL_CLIP_L14:
        n = snprintf(buf, len, "%s/geoclip/clip-vit-large-patch14", base);
        break;
    case CLIPCL_STREETCLIP:
        n = snprintf(buf, len, "%s/streetclip", base);
        break;
    default:
        n = snprintf(buf, len, "%s/geoclip", base);
    }
    return (n > 0 && (size_t)n < len) ? 0 : -1;
}

/* The registry paths (relative to the models root) each kind needs. */
static const char *const kind_files_clip[] = {
    "geoclip/clip-vit-large-patch14/model.safetensors",
    "geoclip/clip-vit-large-patch14/vocab.json",
    "geoclip/clip-vit-large-patch14/merges.txt",
    NULL,
};
static const char *const kind_files_streetclip[] = {
    "streetclip/pytorch_model.bin",
    "streetclip/vocab.json",
    "streetclip/merges.txt",
    NULL,
};
static const char *const kind_files_geoclip[] = {
    "geoclip/image_encoder_mlp_weights.pth",
    "geoclip/location_encoder_weights.pth",
    "geoclip/logit_scale_weights.pth",
    "geoclip/coordinates_100K.csv",
    "geoclip/clip-vit-large-patch14/model.safetensors",
    NULL,
};

static const char *const *kind_files(clipcl_model_kind kind)
{
    switch (kind) {
    case CLIPCL_CLIP_L14:
        return kind_files_clip;
    case CLIPCL_STREETCLIP:
        return kind_files_streetclip;
    case CLIPCL_GEOCLIP:
        return kind_files_geoclip;
    }
    return NULL;
}

/* The pinned size of a registry-relative path, or -1. */
static long long pinned_size(const char *rel)
{
    const clipcl_registry_entry *e = clipcl_registry_find(rel);

    return e ? (long long)e->bytes : -1;
}

/* 1 when root/rel exists with the pinned size (or no entry pins it). */
static int file_ok(const char *root, const char *rel)
{
    char path[2048];
    struct stat st;
    long long want = pinned_size(rel);

    snprintf(path, sizeof(path), "%s/%s", root, rel);
    if (stat(path, &st) != 0)
        return 0;
    if (want >= 0 && (long long)st.st_size != want)
        return 0; /* truncated or foreign */
    return 1;
}

int clipcl_models_present(clipcl_model_kind kind, const char *root,
                          int *n_present, int *n_missing)
{
    char base[1024];
    const char *const *files = kind_files(kind);
    int np = 0, nm = 0, i;

    if (!files)
        return CLIPCL_ERR_ARG;
    if (root && *root)
        snprintf(base, sizeof(base), "%s", root);
    else if (clipcl_default_models_dir(base, sizeof(base)) != 0)
        return CLIPCL_ERR_ARG;
    for (i = 0; files[i]; i++) {
        if (file_ok(base, files[i]))
            np++;
        else
            nm++;
    }
    if (n_present)
        *n_present = np;
    if (n_missing)
        *n_missing = nm;
    return CLIPCL_OK;
}

int clipcl_models_fetch(clipcl_ctx *ctx, clipcl_model_kind kind,
                        const char *root, const clipcl_fetch_options *oin,
                        char *err, size_t errsz)
{
    clipcl_fetch_options dflt;
    const clipcl_fetch_options *o;
    char base[1024];
    const char *const *files = kind_files(kind);
    int i;

    if (!files) {
        snprintf(err, errsz, "clipcl: unknown model kind");
        return CLIPCL_ERR_ARG;
    }
    if (root && *root)
        snprintf(base, sizeof(base), "%s", root);
    else if (clipcl_default_models_dir(base, sizeof(base)) != 0) {
        snprintf(err, errsz,
                 "clipcl: no models root ($CLIPCL_MODELS or $HOME)");
        return CLIPCL_ERR_ARG;
    }
    if (!oin) {
        memset(&dflt, 0, sizeof(dflt));
        o = &dflt;
    }
    else
        o = oin;

    for (i = 0; files[i]; i++) {
        char path[2048];
        const clipcl_registry_entry *e = clipcl_registry_find(files[i]);

        if (file_ok(base, files[i]))
            continue;
        if (!e) {
            snprintf(err, errsz, "clipcl: <%s> is not in the registry",
                     files[i]);
            return CLIPCL_ERR_FORMAT;
        }
        snprintf(path, sizeof(path), "%s/%s", base, files[i]);
        ctx_log(ctx, 1, "fetching %s (%lld bytes)", path, e->bytes);
        {
            clipcl_fetch_opts fo;

            memset(&fo, 0, sizeof(fo));
            fo.offline =
                o->offline ||
                (getenv("CLIPCL_OFFLINE") && *getenv("CLIPCL_OFFLINE") &&
                 strcmp(getenv("CLIPCL_OFFLINE"), "0") != 0);
            fo.yes = o->yes;
            fo.ask_at = 0; /* the 64 MiB default: confirm on the big files */
            fo.confirm = o->confirm;
            fo.progress = o->progress;
            fo.user = o->user;
            if (clipcl_fetch_file(e->url, path, e->bytes, e->sha256, &fo, err,
                                  errsz) != 0)
                /* Network, verification or offline failure: err is set.
                 * A declined download returns 0 and leaves the file
                 * missing; the report below names it. */
                return CLIPCL_ERR_IO;
        }
    }

    /* Whatever is still missing (declined or skipped) is an IO error
     * naming the files. */
    {
        char list[1024];
        size_t used = 0;
        int nm = 0;

        for (i = 0; files[i]; i++) {
            if (file_ok(base, files[i]))
                continue;
            nm++;
            used += (size_t)snprintf(list + used, sizeof(list) - used, "%s%s",
                                     used ? ", " : "", files[i]);
        }
        if (nm) {
            snprintf(err, errsz,
                     "clipcl: %d file(s) still missing under %s: %s (run "
                     "again online, or with --yes)",
                     nm, base, list);
            return CLIPCL_ERR_IO;
        }
    }
    ctx_log(ctx, 1, "all %s weights present under %s",
            clipcl_model_kind_name(kind), base);
    return CLIPCL_OK;
}

/* ------------------------------------------------------------------------
 * Models. */

/* The files each kind loads, relative to its own folder. */
static const char *const dir_files_clip[] = {"model.safetensors", "vocab.json",
                                             "merges.txt", NULL};
static const char *const dir_files_streetclip[] = {
    "pytorch_model.bin", "vocab.json", "merges.txt", NULL};
static const char *const dir_files_geoclip[] = {
    "image_encoder_mlp_weights.pth",
    "location_encoder_weights.pth",
    "logit_scale_weights.pth",
    "coordinates_100K.csv",
    "clip-vit-large-patch14/model.safetensors",
    NULL};

static const char *const *dir_files(clipcl_model_kind kind)
{
    switch (kind) {
    case CLIPCL_CLIP_L14:
        return dir_files_clip;
    case CLIPCL_STREETCLIP:
        return dir_files_streetclip;
    case CLIPCL_GEOCLIP:
        return dir_files_geoclip;
    }
    return NULL;
}

struct clipcl_model {
    clipcl_ctx *ctx;
    clipcl_model_kind kind;
    char dir[1024];
    /* the rank composition (CLIP_L14, STREETCLIP) */
    struct clipcl_streetclip *rank;
    /* GeoCLIP: the CLIP vision tower + the heads + the gallery */
    struct clipcl_vision *vision;
    struct clipcl_geoclip *geo;
    char locenc_path[2048];
    cl_mem d_gallery;
    float *new_coords; /* of a gallery being built, freed if that fails */
    float *coords;     /* host copy of the gallery coordinates (n, 2) */
    int ng;
    int gallery_built;
};

/* stat check with a helpful message; 0 when the file is there. */
static int need_file(const char *dir, const char *rel, char *err, size_t errsz)
{
    char path[2048];
    struct stat st;

    snprintf(path, sizeof(path), "%s/%s", dir, rel);
    if (stat(path, &st) == 0 && st.st_size > 0)
        return 0;
    snprintf(err, errsz,
             "clipcl: <%s> is missing or empty — fetch the weights first "
             "(clipcl fetch, or clipcl_models_fetch)",
             path);
    return -1;
}

static clipcl_model *model_load(clipcl_ctx *ctx, clipcl_model_kind kind,
                                const char *dir, char *err, size_t errsz)
{
    const char *const *files = dir_files(kind);
    clipcl_model *m;
    char path[2048];
    int i;

    if (!ctx || !files) {
        snprintf(err, errsz, "clipcl: null context or unknown model kind");
        return NULL;
    }
    m = G_calloc(1, sizeof(*m));
    m->ctx = ctx;
    m->kind = kind;
    if (dir && *dir)
        snprintf(m->dir, sizeof(m->dir), "%s", dir);
    else if (clipcl_model_dir(kind, NULL, m->dir, sizeof(m->dir)) != 0) {
        G_free(m);
        snprintf(err, errsz, "clipcl: cannot resolve the %s folder",
                 clipcl_model_kind_name(kind));
        return NULL;
    }
    for (i = 0; files[i]; i++) {
        snprintf(path, sizeof(path), "%s/%s", m->dir, files[i]);
        if (need_file(m->dir, files[i], err, errsz) != 0) {
            G_free(m);
            return NULL;
        }
    }

    ctx_progress(ctx, 0.1, "loading weights");
    if (kind == CLIPCL_GEOCLIP) {
        char mlp[2048], loc[2048], logit[2048];

        snprintf(path, sizeof(path),
                 "%s/clip-vit-large-patch14/model.safetensors", m->dir);
        m->vision = clipcl_vision_load(&ctx->ops, path, 224, err, errsz);
        if (!m->vision) {
            G_free(m);
            return NULL;
        }
        snprintf(mlp, sizeof(mlp), "%s/image_encoder_mlp_weights.pth", m->dir);
        snprintf(loc, sizeof(loc), "%s/location_encoder_weights.pth", m->dir);
        snprintf(logit, sizeof(logit), "%s/logit_scale_weights.pth", m->dir);
        snprintf(m->locenc_path, sizeof(m->locenc_path), "%s", loc);
        m->geo = clipcl_geoclip_load(&ctx->ops, mlp, loc, logit, err, errsz);
        if (!m->geo) {
            clipcl_vision_free(m->vision);
            G_free(m);
            return NULL;
        }
    }
    else {
        int size = kind == CLIPCL_STREETCLIP ? CLIPCL_STREETCLIP_SIZE : 224;
        char vocab[2048], merges[2048];

        snprintf(path, sizeof(path), "%s/%s", m->dir,
                 kind == CLIPCL_STREETCLIP ? "pytorch_model.bin"
                                           : "model.safetensors");
        snprintf(vocab, sizeof(vocab), "%s/vocab.json", m->dir);
        snprintf(merges, sizeof(merges), "%s/merges.txt", m->dir);
        m->rank = clipcl_rank_model_load(&ctx->ops, path, vocab, merges, size,
                                         err, errsz);
        if (!m->rank) {
            G_free(m);
            return NULL;
        }
    }
    ctx_progress(ctx, 1.0, "loaded");
    ctx_log(ctx, 1, "loaded %s from %s on %s", clipcl_model_kind_name(kind),
            m->dir, ctx->ocl.device_name);
    return m;
}

clipcl_model *clipcl_model_load(clipcl_ctx *ctx, clipcl_model_kind kind,
                                const char *dir, char *err, size_t errsz)
{
    clipcl_model *m;
    struct guard g;

    if (!ctx)
        return model_load(ctx, kind, dir, err, errsz); /* Reports it. */
    pthread_mutex_lock(&ctx->lock);
    guard_begin(&g, ctx);
    if (setjmp(g.jb) == 0)
        m = model_load(ctx, kind, dir, err, errsz);
    else {
        guard_report("loading the model", err, errsz);
        m = NULL;
    }
    if (m)
        ctx->refs++;
    else {
        /* A partly loaded model holds up to 2 GB of the device. */
        ops_reset(&ctx->ops);
        ocl_release_call(&ctx->ocl);
        if (errsz && is_transient(err))
            add_relaunch(err, errsz);
    }
    guard_end(&g, ctx);
    pthread_mutex_unlock(&ctx->lock);
    return m;
}

void clipcl_model_free(clipcl_model *m)
{
    clipcl_ctx *ctx;

    if (!m)
        return;
    ctx = m->ctx;
    pthread_mutex_lock(&ctx->lock);
    if (m->rank)
        clipcl_streetclip_free(m->rank);
    if (m->geo)
        clipcl_geoclip_free(m->geo);
    if (m->vision)
        clipcl_vision_free(m->vision);
    ocl_release(&ctx->ocl, &m->d_gallery);
    G_free(m->coords);
    G_free(m);
    pthread_mutex_unlock(&ctx->lock);
    ctx_unref(ctx);
}

/* ------------------------------------------------------------------------
 * Inference. */

static int check_image_args(const unsigned char *rgb, int width, int height,
                            int channels, int stride, char *err, size_t errsz)
{
    if (!rgb) {
        snprintf(err, errsz, "clipcl: null image");
        return CLIPCL_ERR_ARG;
    }
    if (width <= 0 || height <= 0) {
        snprintf(err, errsz, "clipcl: image %dx%d out of range", width, height);
        return CLIPCL_ERR_ARG;
    }
    if (channels != 3 && channels != 4) {
        snprintf(err, errsz, "clipcl: %d channels (want 3 RGB or 4 RGBA)",
                 channels);
        return CLIPCL_ERR_ARG;
    }
    if (stride < channels * width) {
        snprintf(err, errsz, "clipcl: stride %d < %d rows of %d channels",
                 stride, width, channels);
        return CLIPCL_ERR_ARG;
    }
    return CLIPCL_OK;
}

/* The 768-float CLIP image embedding: preprocess (PIL-exact, at the
 * kind's size) on the host, the vision tower on the device. Padded rows
 * (stride > channels * width) are copied into a packed buffer. */
static int model_image_embed(clipcl_model *m, const unsigned char *rgb,
                             int width, int height, int channels, int stride,
                             float *embed, char *err, size_t errsz)
{
    clipcl_ctx *ctx = m->ctx;
    int size = m->kind == CLIPCL_STREETCLIP ? CLIPCL_STREETCLIP_SIZE : 224;
    struct clipcl_raw_image img;
    const unsigned char *data = rgb;
    unsigned char *packed = NULL;
    float *buf;
    cl_mem d;
    size_t nelem = (size_t)3 * size * size;

    if (stride != channels * width) {
        packed = G_malloc((size_t)width * height * channels);
        int y;

        for (y = 0; y < height; y++)
            memcpy(packed + (size_t)y * width * channels,
                   rgb + (size_t)y * stride, (size_t)width * channels);
        data = packed;
    }
    img.width = width;
    img.height = height;
    img.channels = channels;
    img.data = data;
    buf = G_malloc(nelem * sizeof(float));
    if (clipcl_preprocess(&img, size, buf, err, errsz) != 0) {
        G_free(packed);
        G_free(buf);
        return CLIPCL_ERR_FORMAT;
    }
    G_free(packed);
    d = ocl_upload(&ctx->ocl, buf, nelem * sizeof(float), "clipcl image");
    G_free(buf);
    if (m->rank) {
        if (clipcl_streetclip_image(m->rank, d, embed, NULL, NULL, 0, err,
                                    errsz) != 0) {
            ocl_release(&ctx->ocl, &d);
            return CLIPCL_ERR_BACKEND;
        }
    }
    else {
        if (clipcl_vision_run(m->vision, d, embed, NULL, NULL, 0, err, errsz) !=
            0) {
            ocl_release(&ctx->ocl, &d);
            return CLIPCL_ERR_BACKEND;
        }
    }
    ocl_release(&ctx->ocl, &d);
    return CLIPCL_OK;
}

/* After a failed call: what grows on demand is dropped, then whatever else
 * the call allocated, so that the same call can be made again. */
static void model_recover(clipcl_model *m)
{
    ops_reset(&m->ctx->ops);
    if (m->rank)
        clipcl_streetclip_reset(m->rank);
    if (m->geo)
        clipcl_geoclip_reset(m->geo);
    G_free(m->new_coords);
    m->new_coords = NULL;
    ocl_release_call(&m->ctx->ocl);
}

static int api_image_embed(clipcl_model *model, const unsigned char *rgb,
                           int width, int height, int channels, int stride,
                           float *out, char *err, size_t errsz)
{
    int rc;

    if (!out) {
        snprintf(err, errsz, "clipcl: null output buffer");
        return CLIPCL_ERR_ARG;
    }
    rc = check_image_args(rgb, width, height, channels, stride, err, errsz);
    if (rc != CLIPCL_OK)
        return rc;
    return model_image_embed(model, rgb, width, height, channels, stride, out,
                             err, errsz);
}

int clipcl_image_embed(clipcl_model *model, const unsigned char *rgb, int width,
                       int height, int channels, int stride, float *out,
                       char *err, size_t errsz)
{
    struct guard g;
    int rc;

    if (!model) {
        snprintf(err, errsz, "clipcl: null model");
        return CLIPCL_ERR_ARG;
    }
    pthread_mutex_lock(&model->ctx->lock);
    guard_begin(&g, model->ctx);
    if (setjmp(g.jb) == 0) {
        rc = api_image_embed(model, rgb, width, height, channels, stride, out,
                             err, errsz);
        if (rc == CLIPCL_ERR_BACKEND || rc == CLIPCL_ERR_OOM)
            add_relaunch(err, errsz);
    }
    else
        rc = guard_report("the image embedding", err, errsz);
    if (rc != CLIPCL_OK)
        model_recover(model);
    guard_end(&g, model->ctx);
    pthread_mutex_unlock(&model->ctx->lock);
    return rc;
}

static int api_text_embed(clipcl_model *model, const char *const *texts, int n,
                          float *out, char *err, size_t errsz)
{
    int ids[CLIPCL_TEXT_CONTEXT];
    int i;

    if (model->kind == CLIPCL_GEOCLIP) {
        snprintf(err, errsz,
                 "clipcl: text embeddings need a CLIP or "
                 "StreetCLIP model, not GeoCLIP");
        return CLIPCL_ERR_UNSUPPORTED;
    }
    if (!texts || n < 1 || !out) {
        snprintf(err, errsz, "clipcl: null texts or output, or n %d", n);
        return CLIPCL_ERR_ARG;
    }
    for (i = 0; i < n; i++) {
        if (!texts[i]) {
            snprintf(err, errsz, "clipcl: texts[%d] is NULL", i);
            return CLIPCL_ERR_ARG;
        }
        if (clipcl_streetclip_tokenize(model->rank, texts[i], ids, err,
                                       errsz) != CLIPCL_TEXT_CONTEXT)
            return CLIPCL_ERR_ARG;
        if (clipcl_streetclip_text(model->rank, ids, CLIPCL_TEXT_CONTEXT,
                                   out + (size_t)i * CLIPCL_TEXT_WIDTH, err,
                                   errsz) != 0)
            return CLIPCL_ERR_BACKEND;
    }
    return CLIPCL_OK;
}

int clipcl_text_embed(clipcl_model *model, const char *const *texts, int n,
                      float *out, char *err, size_t errsz)
{
    struct guard g;
    int rc;

    if (!model) {
        snprintf(err, errsz, "clipcl: null model");
        return CLIPCL_ERR_ARG;
    }
    pthread_mutex_lock(&model->ctx->lock);
    guard_begin(&g, model->ctx);
    if (setjmp(g.jb) == 0) {
        rc = api_text_embed(model, texts, n, out, err, errsz);
        if (rc == CLIPCL_ERR_BACKEND || rc == CLIPCL_ERR_OOM)
            add_relaunch(err, errsz);
    }
    else
        rc = guard_report("the text embedding", err, errsz);
    if (rc != CLIPCL_OK)
        model_recover(model);
    guard_end(&g, model->ctx);
    pthread_mutex_unlock(&model->ctx->lock);
    return rc;
}

static int api_rank(clipcl_model *model, const unsigned char *rgb, int width,
                    int height, int channels, int stride,
                    const char *const *labels, int n, int *out_order,
                    float *out_probs, char *err, size_t errsz)
{
    float *embed, *temb, *lab_probs;
    int ids[CLIPCL_TEXT_CONTEXT];
    int rc, i;

    if (model->kind == CLIPCL_GEOCLIP) {
        snprintf(err, errsz,
                 "clipcl: ranking needs a CLIP or StreetCLIP "
                 "model, not GeoCLIP");
        return CLIPCL_ERR_UNSUPPORTED;
    }
    if (!labels || n < 1 || n > CLIPCL_STREETCLIP_MAX_LABELS || !out_order ||
        !out_probs) {
        snprintf(err, errsz,
                 "clipcl: null labels or output, or n %d out of range (1..%d)",
                 n, CLIPCL_STREETCLIP_MAX_LABELS);
        return CLIPCL_ERR_ARG;
    }
    rc = check_image_args(rgb, width, height, channels, stride, err, errsz);
    if (rc != CLIPCL_OK)
        return rc;
    embed = G_malloc(CLIPCL_TEXT_WIDTH * sizeof(float));
    temb = G_malloc((size_t)n * CLIPCL_TEXT_WIDTH * sizeof(float));
    lab_probs = G_malloc((size_t)n * sizeof(float));
    if (!embed || !temb || !lab_probs) {
        G_free(embed);
        G_free(temb);
        G_free(lab_probs);
        snprintf(err, errsz, "clipcl: out of memory");
        return CLIPCL_ERR_OOM;
    }
    rc = model_image_embed(model, rgb, width, height, channels, stride, embed,
                           err, errsz);
    if (rc == CLIPCL_OK) {
        for (i = 0; i < n && rc == CLIPCL_OK; i++) {
            if (!labels[i]) {
                snprintf(err, errsz, "clipcl: labels[%d] is NULL", i);
                rc = CLIPCL_ERR_ARG;
                break;
            }
            if (clipcl_streetclip_tokenize(model->rank, labels[i], ids, err,
                                           errsz) != CLIPCL_TEXT_CONTEXT) {
                rc = CLIPCL_ERR_ARG;
                break;
            }
            if (clipcl_streetclip_text(model->rank, ids, CLIPCL_TEXT_CONTEXT,
                                       temb + (size_t)i * CLIPCL_TEXT_WIDTH,
                                       err, errsz) != 0) {
                rc = CLIPCL_ERR_BACKEND;
                break;
            }
        }
    }
    if (rc == CLIPCL_OK &&
        clipcl_streetclip_rank(model->rank, embed, temb, n, out_order,
                               lab_probs, err, errsz) != 0)
        rc = CLIPCL_ERR_BACKEND;
    /* The public contract is rank-aligned: out_probs[j] is the
     * probability of out_order[j] (the internal rank leaves probs
     * label-indexed). */
    if (rc == CLIPCL_OK) {
        int j;

        for (j = 0; j < n; j++) {
            /* As in clipcl_geolocate: never index by an unvalidated
             * backend-supplied order. */
            if (out_order[j] < 0 || out_order[j] >= n) {
                snprintf(err, errsz,
                         "clipcl: rank: backend order %d outside 0..%d",
                         out_order[j], n - 1);
                rc = CLIPCL_ERR_BACKEND;
                break;
            }
            out_probs[j] = lab_probs[out_order[j]];
        }
    }
    G_free(embed);
    G_free(temb);
    G_free(lab_probs);
    return rc;
}

int clipcl_rank(clipcl_model *model, const unsigned char *rgb, int width,
                int height, int channels, int stride, const char *const *labels,
                int n, int *out_order, float *out_probs, char *err,
                size_t errsz)
{
    struct guard g;
    int rc;

    if (!model) {
        snprintf(err, errsz, "clipcl: null model");
        return CLIPCL_ERR_ARG;
    }
    pthread_mutex_lock(&model->ctx->lock);
    guard_begin(&g, model->ctx);
    if (setjmp(g.jb) == 0) {
        rc = api_rank(model, rgb, width, height, channels, stride, labels, n,
                      out_order, out_probs, err, errsz);
        if (rc == CLIPCL_ERR_BACKEND || rc == CLIPCL_ERR_OOM)
            add_relaunch(err, errsz);
    }
    else
        rc = guard_report("the ranking", err, errsz);
    if (rc != CLIPCL_OK)
        model_recover(model);
    guard_end(&g, model->ctx);
    pthread_mutex_unlock(&model->ctx->lock);
    return rc;
}

/* ------------------------------------------------------------------------
 * GeoCLIP: the gallery and the geolocation. */

/* Read a "LAT,LON" CSV (a header line, then rows; malformed lines are
 * skipped) into coords (n, 2), at most max rows. Returns the row count,
 * or -1 with err; more than max valid rows is an error, not a silent
 * truncation. */
static int load_csv(const char *path, float *coords, int max, char *err,
                    size_t errsz)
{
    FILE *f = fopen(path, "rb");
    char line[128];
    int n = 0;

    if (!f) {
        snprintf(err, errsz, "clipcl: cannot open <%s>", path);
        return -1;
    }
    if (!fgets(line, sizeof(line), f)) { /* header */
        fclose(f);
        snprintf(err, errsz, "clipcl: <%s> is empty", path);
        return -1;
    }
    for (;;) {
        float lat, lon;

        if (!fgets(line, sizeof(line), f))
            break;
        if (sscanf(line, "%f,%f", &lat, &lon) != 2)
            continue;
        if (n == max) {
            fclose(f);
            snprintf(err, errsz,
                     "clipcl: <%s> has more than %d points; split it or "
                     "raise CLIPCL_GALLERY_MAX",
                     path, max);
            return -1;
        }
        coords[2 * n] = lat;
        coords[2 * n + 1] = lon;
        n++;
    }
    fclose(f);
    if (n == 0) {
        snprintf(err, errsz, "clipcl: <%s> holds no LAT,LON row", path);
        return -1;
    }
    return n;
}

/* Build (or read from the disk cache) the gallery of csv (NULL: the
 * model's default). Replaces any gallery built before. */
static int gallery_ensure(clipcl_model *m, const char *csv, char *err,
                          size_t errsz)
{
    clipcl_ctx *ctx = m->ctx;
    char csv_path[2048], key_hex[33], cache[2048];
    float *coords;
    int n;

    if (csv && *csv)
        snprintf(csv_path, sizeof(csv_path), "%s", csv);
    else
        snprintf(csv_path, sizeof(csv_path), "%s/coordinates_100K.csv", m->dir);
    if (clipcl_geoclip_cache_key(m->locenc_path, csv_path, key_hex, err,
                                 errsz) != 0)
        return CLIPCL_ERR_IO;
    snprintf(cache, sizeof(cache), "%s/gallery-%s.bin", m->dir, key_hex);

    coords = G_malloc((size_t)CLIPCL_GALLERY_MAX * 2 * sizeof(float));
    if (!coords) {
        snprintf(err, errsz, "clipcl: out of memory");
        return CLIPCL_ERR_OOM;
    }
    m->new_coords = coords;
    ctx_progress(ctx, 0.1, "reading gallery CSV");
    n = load_csv(csv_path, coords, CLIPCL_GALLERY_MAX, err, errsz);
    if (n < 0)
        return CLIPCL_ERR_IO;
    ctx_progress(ctx, 0.3, "encoding gallery on the device");
    /* A gallery already built is released only once the new one is in
     * hand: a failed build keeps the old gallery usable. */
    {
        cl_mem d = clipcl_geoclip_gallery(m->geo, coords, n, cache, err, errsz);

        if (!d)
            return CLIPCL_ERR_BACKEND;
        /* The gallery outlives this call, even if geolocate fails later. */
        ocl_keep(&ctx->ocl, d);
        ocl_release(&ctx->ocl, &m->d_gallery);
        G_free(m->coords);
        m->d_gallery = d;
        m->coords = coords;
        m->new_coords = NULL;
        m->ng = n;
        m->gallery_built = 1;
    }
    ctx_progress(ctx, 1.0, "gallery ready");
    ctx_log(ctx, 1, "gallery: %d points from %s", n, csv_path);
    return CLIPCL_OK;
}

static int api_gallery_build(clipcl_model *model, const char *csv, char *err,
                             size_t errsz)
{
    if (model->kind != CLIPCL_GEOCLIP) {
        snprintf(err, errsz, "clipcl: the gallery is a GeoCLIP thing");
        return CLIPCL_ERR_UNSUPPORTED;
    }
    if (!model->geo) {
        snprintf(err, errsz, "clipcl: null GeoCLIP heads");
        return CLIPCL_ERR_BACKEND;
    }
    return gallery_ensure(model, csv, err, errsz);
}

int clipcl_gallery_build(clipcl_model *model, const char *csv, char *err,
                         size_t errsz)
{
    struct guard g;
    int rc;

    if (!model) {
        snprintf(err, errsz, "clipcl: null model");
        return CLIPCL_ERR_ARG;
    }
    pthread_mutex_lock(&model->ctx->lock);
    guard_begin(&g, model->ctx);
    if (setjmp(g.jb) == 0) {
        rc = api_gallery_build(model, csv, err, errsz);
        if (rc == CLIPCL_ERR_BACKEND || rc == CLIPCL_ERR_OOM)
            add_relaunch(err, errsz);
    }
    else
        rc = guard_report("the gallery build", err, errsz);
    if (rc != CLIPCL_OK)
        model_recover(model);
    guard_end(&g, model->ctx);
    pthread_mutex_unlock(&model->ctx->lock);
    return rc;
}

static int api_geolocate(clipcl_model *model, const unsigned char *rgb,
                         int width, int height, int channels, int stride,
                         int top_k, clipcl_geo_pred *out, char *err,
                         size_t errsz)
{
    float embed[CLIPCL_TEXT_WIDTH], feat[CLIPCL_GEO_DIM];
    int *idxs;
    float *probs;
    int rc, i;

    if (model->kind != CLIPCL_GEOCLIP) {
        snprintf(err, errsz, "clipcl: geolocate needs a GeoCLIP model");
        return CLIPCL_ERR_UNSUPPORTED;
    }
    if (!out) {
        snprintf(err, errsz, "clipcl: null output buffer");
        return CLIPCL_ERR_ARG;
    }
    if (top_k < 1) {
        snprintf(err, errsz, "clipcl: top_k %d out of range", top_k);
        return CLIPCL_ERR_ARG;
    }
    rc = check_image_args(rgb, width, height, channels, stride, err, errsz);
    if (rc != CLIPCL_OK)
        return rc;
    if (!model->gallery_built &&
        (rc = gallery_ensure(model, NULL, err, errsz)) != CLIPCL_OK)
        return rc;
    if (top_k > model->ng) {
        snprintf(err, errsz, "clipcl: top_k %d > gallery size %d", top_k,
                 model->ng);
        return CLIPCL_ERR_ARG;
    }
    rc = model_image_embed(model, rgb, width, height, channels, stride, embed,
                           err, errsz);
    if (rc != CLIPCL_OK)
        return rc;
    if (clipcl_geoclip_image_head(model->geo, embed, feat, err, errsz) != 0)
        return CLIPCL_ERR_BACKEND;
    idxs = G_malloc((size_t)top_k * sizeof(int));
    probs = G_malloc((size_t)top_k * sizeof(float));
    if (!idxs || !probs) {
        G_free(idxs);
        G_free(probs);
        snprintf(err, errsz, "clipcl: out of memory");
        return CLIPCL_ERR_OOM;
    }
    if (clipcl_geoclip_predict(model->geo, feat, model->d_gallery, model->ng,
                               top_k, idxs, probs, err, errsz) != 0) {
        G_free(idxs);
        G_free(probs);
        return CLIPCL_ERR_BACKEND;
    }
    for (i = 0; i < top_k; i++) {
        /* A public API must not segfault on a backend that hands back
         * an index outside the gallery (P9: an intermittent read-back
         * under PoCL did exactly that; the guard turns any such event
         * into an error naming the bad index and dumping both arrays —
         * the captured values were float bit patterns of probabilities,
         * so the dump shows whether probs stayed sane (read-side mix-up)
         * or went denormal (write-side mix-up)). */
        if (idxs[i] < 0 || idxs[i] >= model->ng) {
            char dump[640];
            size_t off = 0;
            int j;

            for (j = 0; j < top_k && (size_t)off < sizeof dump - 48; j++)
                off += (size_t)snprintf(dump + off, sizeof dump - off,
                                        " [%d]=%d/%g", j, idxs[j],
                                        (double)probs[j]);
            snprintf(err, errsz,
                     "clipcl: geolocate: backend index %d outside 0..%d;"
                     " idxs/probs%s",
                     idxs[i], model->ng - 1, dump);
            G_free(idxs);
            G_free(probs);
            return CLIPCL_ERR_BACKEND;
        }
        out[i].lat = model->coords[2 * (size_t)idxs[i]];
        out[i].lon = model->coords[2 * (size_t)idxs[i] + 1];
        out[i].prob = probs[i];
    }
    G_free(idxs);
    G_free(probs);
    return CLIPCL_OK;
}

int clipcl_geolocate(clipcl_model *model, const unsigned char *rgb, int width,
                     int height, int channels, int stride, int top_k,
                     clipcl_geo_pred *out, char *err, size_t errsz)
{
    struct guard g;
    int rc;

    if (!model) {
        snprintf(err, errsz, "clipcl: null model");
        return CLIPCL_ERR_ARG;
    }
    pthread_mutex_lock(&model->ctx->lock);
    guard_begin(&g, model->ctx);
    if (setjmp(g.jb) == 0) {
        rc = api_geolocate(model, rgb, width, height, channels, stride, top_k,
                           out, err, errsz);
        if (rc == CLIPCL_ERR_BACKEND || rc == CLIPCL_ERR_OOM)
            add_relaunch(err, errsz);
    }
    else
        rc = guard_report("the geolocation", err, errsz);
    if (rc != CLIPCL_OK)
        model_recover(model);
    guard_end(&g, model->ctx);
    pthread_mutex_unlock(&model->ctx->lock);
    return rc;
}
