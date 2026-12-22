/*
 * MODULE:     clipcl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Command-line front end of libclipcl: geolocate photos with
 *             GeoCLIP, rank zero-shot labels with CLIP or StreetCLIP,
 *             dump embeddings, inspect and fetch the pinned weights.
 *             Images are decoded here with GDAL (the library stays
 *             decoder-free). Progress goes to the terminal and to
 *             MetaMonitor (https://github.com/YannChemin/MetaMonitor).
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <errno.h>
#include <getopt.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include <gdal.h>

#include <clipcl.h>

enum opt_ids { O_PRECISION = 128, O_JSON, O_TEXT };

/* ------------------------------------------------------------------------
 * Usage. */

static void usage(FILE *f)
{
    fprintf(
        f,
        "Usage: clipcl [OPTIONS] COMMAND [ARGS...]\n"
        "Geolocate photos, rank zero-shot labels and dump CLIP embeddings "
        "with\n"
        "OpenCL. Images are any GDAL raster (JPEG, PNG, GeoTIFF, ...).\n"
        "\n"
        "Commands:\n"
        "  geolocate IMAGE...       GeoCLIP: top-k GPS guesses per photo "
        "(default 5)\n"
        "  rank IMAGE LABEL...      zero-shot label ranking (CLIP or "
        "StreetCLIP)\n"
        "  embed IMAGE...           the 768-float image embedding per photo\n"
        "  embed --text TEXT...     the 768-float text embedding per text\n"
        "  info                     device, model folders and which weights "
        "are present\n"
        "  fetch [KIND...]          download missing weights (clip, "
        "geoclip; streetclip\n"
        "                           only when named: CC-BY-NC-4.0, optional)\n"
        "  selftest                 version, devices, and a quick load + "
        "embed of every\n"
        "                           model kind whose weights are present\n"
        "\n"
        "Options:\n"
        "  -m, --model KIND         clip (default), streetclip, geoclip\n"
        "  -d, --device SUBSTR      device substring or \"P:D\" indices "
        "($CLIPCL_DEVICE)\n"
        "  -p, --profile P          auto, cpu, igpu, dgpu, egpu "
        "($CLIPCL_PROFILE)\n"
        "      --precision P        fp32 (default) or fp16 (half weights)\n"
        "  -g, --gallery FILE.csv   custom \"LAT,LON\" gallery for geolocate\n"
        "  -k, --top-k N            geolocate results per photo (default "
        "5)\n"
        "      --json               JSON output\n"
        "      --text               embed: text embeddings, not images\n"
        "      --no-download        never fetch (fetch reports missing "
        "files only)\n"
        "  -y, --yes                fetch: download everything missing, "
        "asking nothing\n"
        "  -v, --verbose            more messages (-vv details, -vvv "
        "kernel timing)\n"
        "  -q, --quiet              no messages and no progress\n"
        "  -V, --version            print the version\n"
        "  -h, --help               this help\n"
        "\n"
        "Weights live in $CLIPCL_MODELS or $HOME/models, pinned by size and\n"
        "SHA-256; run \"clipcl fetch\" once to download them. StreetCLIP "
        "is\n"
        "CC-BY-NC-4.0: optional, never required, never redistributed.\n");
}

/* ------------------------------------------------------------------------
 * Progress: a line on the terminal, and a MetaMonitor slot
 * (https://github.com/YannChemin/MetaMonitor): a JSON file replaced
 * atomically, at most once a second. Best effort; never fails the run.
 * The run is phased: model load, optional gallery build, then the
 * images or texts; a phase maps its own 0..1 onto its slice of the
 * whole. */

static struct {
    char dir[PATH_MAX], id[64], name[128];
    int tty;
    double last_slot, last_tty;
    double base, span, pct;
} pg;

static double now_s(void)
{
    struct timeval tv;

    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

static void mm_init(const char *command, int tty)
{
    const char *d = getenv("METAMONITOR_SPOOL");
    char buf[PATH_MAX];
    struct stat st;

    pg.tty = tty;
    if (!d) {
        const char *x = getenv("XDG_RUNTIME_DIR");

        if (x)
            snprintf(buf, sizeof(buf), "%s/metamonitor/slots", x);
        else
            snprintf(buf, sizeof(buf), "/run/user/%u/metamonitor/slots",
                     (unsigned)getuid());
        d = buf;
    }
    if (stat(d, &st) == 0 && S_ISDIR(st.st_mode))
        snprintf(pg.dir, sizeof(pg.dir), "%s", d);
    snprintf(pg.id, sizeof(pg.id), "clipcl-%s-%ld", command, (long)getpid());
    snprintf(pg.name, sizeof(pg.name), "clipcl %s", command);
}

static void mm_write(double pct, const char *detail, const char *state,
                     int force)
{
    char tmp[PATH_MAX + 80], dst[PATH_MAX + 80];
    const double t = now_s();
    FILE *f;

    if (!pg.dir[0] || (!force && t - pg.last_slot < 1.0))
        return;
    pg.last_slot = t;
    snprintf(tmp, sizeof(tmp), "%s/.%s.tmp", pg.dir, pg.id);
    snprintf(dst, sizeof(dst), "%s/%s", pg.dir, pg.id);
    f = fopen(tmp, "w");
    if (!f)
        return;
    fprintf(f, "{\"name\":\"%s\",\"percent\":%.1f,\"detail\":\"", pg.name, pct);
    for (const char *s = detail; s && *s; s++)
        if (*s != '"' && *s != '\\' && (unsigned char)*s >= 0x20)
            fputc(*s, f);
    fprintf(f, "\",\"state\":\"%s\",\"pid\":%ld}\n", state, (long)getpid());
    if (fclose(f) == 0)
        (void)rename(tmp, dst);
    else
        (void)unlink(tmp);
}

/* Start a phase: base..base+span of the whole run. */
static void pg_phase(double base, double span)
{
    pg.base = base;
    pg.span = span;
}

static void on_progress(void *user, double fraction, const char *stage)
{
    double pct = 100.0 * (pg.base + pg.span * (fraction < 0.0   ? 0.0
                                               : fraction > 1.0 ? 1.0
                                                                : fraction));
    char detail[160];

    (void)user;
    if (pct < pg.pct)
        pct = pg.pct;
    pg.pct = pct;
    snprintf(detail, sizeof(detail), "%s", stage ? stage : "");
    mm_write(pct, detail, "running", 0);
    if (pg.tty && now_s() - pg.last_tty >= 0.2) {
        pg.last_tty = now_s();
        fprintf(stderr, "\rclipcl: %5.1f%%  %-40s", pct, detail);
        fflush(stderr);
    }
}

static void tty_clear(void)
{
    if (pg.tty && pg.last_tty > 0) {
        fprintf(stderr, "\r%60s\r", "");
        fflush(stderr);
        pg.last_tty = 0;
    }
}

/* ------------------------------------------------------------------------
 * JSON strings. */

static void json_escape(FILE *f, const char *s)
{
    fputc('"', f);
    for (; s && *s; s++) {
        unsigned char c = (unsigned char)*s;

        switch (c) {
        case '"':
            fputs("\\\"", f);
            break;
        case '\\':
            fputs("\\\\", f);
            break;
        case '\n':
            fputs("\\n", f);
            break;
        case '\r':
            fputs("\\r", f);
            break;
        case '\t':
            fputs("\\t", f);
            break;
        default:
            if (c < 0x20)
                fprintf(f, "\\u%04x", c);
            else
                fputc(c, f);
        }
    }
    fputc('"', f);
}

/* ------------------------------------------------------------------------
 * Images: GDAL decode to HWC uint8 (the library drops a 4th band like
 * PIL's convert("RGB")). */

struct image {
    uint8_t *data;
    int w, h, nb;
};

static int image_decode(const char *path, struct image *im, char *err,
                        size_t errsz)
{
    GDALDatasetH ds;
    int b, x, y;

    memset(im, 0, sizeof(*im));
    ds = GDALOpenEx(path, GDAL_OF_RASTER, NULL, NULL, NULL);
    if (!ds) {
        snprintf(err, errsz, "GDAL cannot open <%s>", path);
        return -1;
    }
    im->w = GDALGetRasterXSize(ds);
    im->h = GDALGetRasterYSize(ds);
    im->nb = GDALGetRasterCount(ds);
    if (im->w <= 0 || im->h <= 0 || im->nb < 3 || im->nb > 4) {
        snprintf(err, errsz, "<%s>: unexpected geometry %dx%d bands %d", path,
                 im->w, im->h, im->nb);
        GDALClose(ds);
        return -1;
    }
    im->data = calloc((size_t)im->w * im->h * im->nb, 1);
    if (!im->data) {
        GDALClose(ds);
        snprintf(err, errsz, "out of memory");
        return -1;
    }
    for (b = 0; b < im->nb; b++) {
        unsigned char *band = malloc((size_t)im->w * im->h);
        CPLErr e;

        if (!band) {
            free(im->data);
            im->data = NULL;
            GDALClose(ds);
            snprintf(err, errsz, "out of memory");
            return -1;
        }
        e = GDALRasterIO(GDALGetRasterBand(ds, b + 1), GF_Read, 0, 0, im->w,
                         im->h, band, im->w, im->h, GDT_Byte, 0, 0);
        if (e == CE_Failure) {
            free(band);
            free(im->data);
            im->data = NULL;
            GDALClose(ds);
            snprintf(err, errsz, "GDALRasterIO failed on <%s> band %d", path,
                     b);
            return -1;
        }
        for (y = 0; y < im->h; y++)
            for (x = 0; x < im->w; x++)
                im->data[((size_t)y * im->w + x) * im->nb + b] =
                    band[(size_t)y * im->w + x];
        free(band);
    }
    GDALClose(ds);
    return 0;
}

static void image_free(struct image *im)
{
    free(im->data);
    im->data = NULL;
}

/* ------------------------------------------------------------------------
 * The context: options, device line, progress wiring. */

struct cli_opts {
    const char *model;   /* -m; NULL: the command's default */
    const char *device;  /* -d */
    const char *profile; /* -p */
    const char *precision;
    const char *gallery; /* -g */
    int topk;
    int json, text_mode, yes, offline;
    int verbose, quiet;
};

static clipcl_ctx *make_ctx(const struct cli_opts *o, char *err, size_t errsz)
{
    clipcl_ctx_options co;
    int p;

    clipcl_ctx_options_default(&co);
    if (o->device)
        co.device = o->device;
    if (o->profile) {
        p = clipcl_profile_parse(o->profile);
        if (p < 0) {
            snprintf(err, errsz,
                     "unknown profile <%s> (auto, cpu, igpu, "
                     "dgpu, egpu)",
                     o->profile);
            return NULL;
        }
        co.profile = (clipcl_profile)p;
    }
    if (o->precision) {
        p = clipcl_precision_parse(o->precision);
        if (p < 0) {
            snprintf(err, errsz, "unknown precision <%s> (fp32, fp16)",
                     o->precision);
            return NULL;
        }
        co.precision = (clipcl_precision)p;
    }
    co.verbose = o->verbose;
    if (!o->quiet) {
        co.progress = on_progress;
        co.log = NULL; /* messages on stderr per verbose */
    }
    return clipcl_ctx_create(&co, err, errsz);
}

/* The kind name of -m, or the command default. */
static clipcl_model_kind pick_kind(const struct cli_opts *o,
                                   clipcl_model_kind dflt, char *err,
                                   size_t errsz)
{
    if (!o->model)
        return dflt;
    if (strcmp(o->model, "clip") == 0)
        return CLIPCL_CLIP_L14;
    if (strcmp(o->model, "streetclip") == 0)
        return CLIPCL_STREETCLIP;
    if (strcmp(o->model, "geoclip") == 0)
        return CLIPCL_GEOCLIP;
    snprintf(err, errsz, "unknown model <%s> (clip, streetclip, geoclip)",
             o->model);
    return (clipcl_model_kind)-1;
}

/* ------------------------------------------------------------------------
 * Commands. */

static int cmd_geolocate(const struct cli_opts *o, int argc, char **argv)
{
    clipcl_model_kind kind;
    clipcl_ctx *ctx;
    clipcl_model *m;
    char err[2048];
    clipcl_geo_pred *top;
    int rc = 0, i, k;

    kind = pick_kind(o, CLIPCL_GEOCLIP, err, sizeof err);
    if (kind == (clipcl_model_kind)-1) {
        fprintf(stderr, "clipcl: %s\n", err);
        return 1;
    }
    if (kind != CLIPCL_GEOCLIP) {
        fprintf(stderr,
                "clipcl: geolocate needs the geoclip model "
                "(got <%s>)\n",
                o->model);
        return 1;
    }
    if (argc < 1) {
        fprintf(stderr, "clipcl: geolocate needs at least one image\n");
        return 1;
    }
    k = o->topk;
    if (k < 1 || k > 100000) {
        fprintf(stderr, "clipcl: --top-k %d out of range (1..100000)\n", k);
        return 1;
    }
    ctx = make_ctx(o, err, sizeof err);
    if (!ctx) {
        fprintf(stderr, "clipcl: %s\n", err);
        return 1;
    }
    top = malloc((size_t)k * sizeof(*top));
    if (!top) {
        fprintf(stderr, "clipcl: out of memory\n");
        clipcl_ctx_destroy(ctx);
        return 1;
    }
    pg_phase(0.0, 0.4);
    m = clipcl_model_load(ctx, CLIPCL_GEOCLIP, NULL, err, sizeof err);
    if (!m) {
        fprintf(stderr, "clipcl: %s\n", err);
        fprintf(stderr, "clipcl: run \"clipcl fetch geoclip\" first\n");
        clipcl_ctx_destroy(ctx);
        free(top);
        return 1;
    }
    pg_phase(0.4, 0.3);
    if (clipcl_gallery_build(m, o->gallery, err, sizeof err) != 0) {
        fprintf(stderr, "clipcl: %s\n", err);
        rc = 1;
        goto geo_out;
    }
    for (i = 0; i < argc; i++) {
        struct image im;
        int j;

        pg_phase(0.7 + 0.3 * (double)i / argc, 0.3 / argc);
        if (image_decode(argv[i], &im, err, sizeof err) != 0) {
            fprintf(stderr, "clipcl: %s\n", err);
            rc = 1;
            continue;
        }
        if (clipcl_geolocate(m, im.data, im.w, im.h, im.nb, im.w * im.nb, k,
                             top, err, sizeof err) != 0) {
            fprintf(stderr, "clipcl: %s: %s\n", argv[i], err);
            image_free(&im);
            rc = 1;
            continue;
        }
        image_free(&im);
        if (o->json) {
            printf("{\"image\":");
            json_escape(stdout, argv[i]);
            printf(",\"top\":[");
            for (j = 0; j < k; j++)
                printf("%s{\"lat\":%.6f,\"lon\":%.6f,\"prob\":%.6f}",
                       j ? "," : "", (double)top[j].lat, (double)top[j].lon,
                       (double)top[j].prob);
            printf("]}\n");
        }
        else {
            printf("%s:\n", argv[i]);
            for (j = 0; j < k; j++)
                printf("  %d  %10.5f %11.5f  %.6f\n", j + 1, (double)top[j].lat,
                       (double)top[j].lon, (double)top[j].prob);
        }
        mm_write(100.0 * (0.7 + 0.3 * (double)(i + 1) / argc), argv[i],
                 "running", 1);
    }
geo_out:
    tty_clear();
    mm_write(100.0, rc ? "failed" : "done", rc ? "failed" : "done", 1);
    free(top);
    clipcl_model_free(m);
    clipcl_ctx_destroy(ctx);
    return rc;
}

static int cmd_rank(const struct cli_opts *o, int argc, char **argv)
{
    clipcl_model_kind kind;
    clipcl_ctx *ctx;
    clipcl_model *m;
    char err[2048];
    const char *const *labels;
    struct image im;
    int *order = NULL;
    float *probs = NULL;
    int rc = 0, i, nlab;

    kind = pick_kind(o, CLIPCL_CLIP_L14, err, sizeof err);
    if (kind == (clipcl_model_kind)-1) {
        fprintf(stderr, "clipcl: %s\n", err);
        return 1;
    }
    if (kind == CLIPCL_GEOCLIP) {
        fprintf(stderr, "clipcl: rank needs clip or streetclip\n");
        return 1;
    }
    if (argc < 2) {
        fprintf(stderr, "clipcl: rank needs an image and at least one "
                        "label\n");
        return 1;
    }
    nlab = argc - 1;
    if (nlab > 64) {
        fprintf(stderr, "clipcl: at most 64 labels (got %d)\n", nlab);
        return 1;
    }
    ctx = make_ctx(o, err, sizeof err);
    if (!ctx) {
        fprintf(stderr, "clipcl: %s\n", err);
        return 1;
    }
    pg_phase(0.0, 0.5);
    m = clipcl_model_load(ctx, kind, NULL, err, sizeof err);
    if (!m) {
        fprintf(stderr, "clipcl: %s\n", err);
        fprintf(stderr, "clipcl: run \"clipcl fetch %s\" first\n",
                kind == CLIPCL_STREETCLIP ? "streetclip" : "clip");
        clipcl_ctx_destroy(ctx);
        return 1;
    }
    labels = (const char *const *)(argv + 1);
    order = malloc((size_t)nlab * sizeof(int));
    probs = malloc((size_t)nlab * sizeof(float));
    if (!order || !probs) {
        fprintf(stderr, "clipcl: out of memory\n");
        rc = 1;
        goto rank_out;
    }
    pg_phase(0.5, 0.5);
    if (image_decode(argv[0], &im, err, sizeof err) != 0) {
        fprintf(stderr, "clipcl: %s\n", err);
        rc = 1;
        goto rank_out;
    }
    if (clipcl_rank(m, im.data, im.w, im.h, im.nb, im.w * im.nb, labels, nlab,
                    order, probs, err, sizeof err) != 0) {
        fprintf(stderr, "clipcl: %s: %s\n", argv[0], err);
        image_free(&im);
        rc = 1;
        goto rank_out;
    }
    image_free(&im);
    if (o->json) {
        printf("{\"image\":");
        json_escape(stdout, argv[0]);
        printf(",\"rank\":[");
        for (i = 0; i < nlab; i++) {
            printf("%s{\"label\":", i ? "," : "");
            json_escape(stdout, labels[order[i]]);
            printf(",\"prob\":%.6f}", (double)probs[i]);
        }
        printf("]}\n");
    }
    else {
        printf("%s:\n", argv[0]);
        for (i = 0; i < nlab; i++)
            printf("  %d  %.6f  %s\n", i + 1, (double)probs[i],
                   labels[order[i]]);
    }
rank_out:
    tty_clear();
    mm_write(100.0, rc ? "failed" : "done", rc ? "failed" : "done", 1);
    free(order);
    free(probs);
    clipcl_model_free(m);
    clipcl_ctx_destroy(ctx);
    return rc;
}

static int cmd_embed(const struct cli_opts *o, int argc, char **argv)
{
    clipcl_model_kind kind;
    clipcl_ctx *ctx;
    clipcl_model *m;
    char err[2048];
    int rc = 0, i;

    kind = pick_kind(o, CLIPCL_CLIP_L14, err, sizeof err);
    if (kind == (clipcl_model_kind)-1) {
        fprintf(stderr, "clipcl: %s\n", err);
        return 1;
    }
    if (argc < 1) {
        fprintf(stderr, "clipcl: embed needs images (or --text and "
                        "texts)\n");
        return 1;
    }
    ctx = make_ctx(o, err, sizeof err);
    if (!ctx) {
        fprintf(stderr, "clipcl: %s\n", err);
        return 1;
    }
    pg_phase(0.0, 0.5);
    m = clipcl_model_load(ctx, kind, NULL, err, sizeof err);
    if (!m) {
        fprintf(stderr, "clipcl: %s\n", err);
        fprintf(stderr, "clipcl: run \"clipcl fetch %s\" first\n",
                kind == CLIPCL_STREETCLIP ? "streetclip" : "clip");
        clipcl_ctx_destroy(ctx);
        return 1;
    }
    if (o->text_mode) {
        if (kind == CLIPCL_GEOCLIP) {
            fprintf(stderr, "clipcl: geoclip has no text side\n");
            rc = 1;
            goto embed_out;
        }
        pg_phase(0.5, 0.5);
        for (i = 0; i < argc; i++) {
            float *emb = malloc(768 * sizeof(float));

            if (!emb) {
                fprintf(stderr, "clipcl: out of memory\n");
                rc = 1;
                break;
            }
            if (clipcl_text_embed(m, (const char *const *)(argv + i), 1, emb,
                                  err, sizeof err) != 0) {
                fprintf(stderr, "clipcl: <%s>: %s\n", argv[i], err);
                free(emb);
                rc = 1;
                continue;
            }
            if (o->json) {
                int j;

                printf("{\"text\":");
                json_escape(stdout, argv[i]);
                printf(",\"embedding\":[");
                for (j = 0; j < 768; j++)
                    printf("%s%.6e", j ? "," : "", (double)emb[j]);
                printf("]}\n");
            }
            else {
                int j;

                for (j = 0; j < 768; j++)
                    printf("%s%.6e", j ? " " : "", (double)emb[j]);
                printf("\n");
            }
            free(emb);
            mm_write(100.0 * (0.5 + 0.5 * (double)(i + 1) / argc), argv[i],
                     "running", 1);
        }
    }
    else {
        for (i = 0; i < argc; i++) {
            struct image im;
            float *emb = malloc(768 * sizeof(float));

            if (!emb) {
                fprintf(stderr, "clipcl: out of memory\n");
                rc = 1;
                break;
            }
            pg_phase(0.5 + 0.5 * (double)i / argc, 0.5 / argc);
            if (image_decode(argv[i], &im, err, sizeof err) != 0) {
                fprintf(stderr, "clipcl: %s\n", err);
                free(emb);
                rc = 1;
                continue;
            }
            if (clipcl_image_embed(m, im.data, im.w, im.h, im.nb, im.w * im.nb,
                                   emb, err, sizeof err) != 0) {
                fprintf(stderr, "clipcl: %s: %s\n", argv[i], err);
                image_free(&im);
                free(emb);
                rc = 1;
                continue;
            }
            image_free(&im);
            if (o->json) {
                int j;

                printf("{\"image\":");
                json_escape(stdout, argv[i]);
                printf(",\"embedding\":[");
                for (j = 0; j < 768; j++)
                    printf("%s%.6e", j ? "," : "", (double)emb[j]);
                printf("]}\n");
            }
            else {
                printf("%s:", argv[i]);
                {
                    int j;

                    for (j = 0; j < 768; j++)
                        printf(" %.6e", (double)emb[j]);
                }
                printf("\n");
            }
            free(emb);
            mm_write(100.0 * (0.5 + 0.5 * (double)(i + 1) / argc), argv[i],
                     "running", 1);
        }
    }
embed_out:
    tty_clear();
    mm_write(100.0, rc ? "failed" : "done", rc ? "failed" : "done", 1);
    clipcl_model_free(m);
    clipcl_ctx_destroy(ctx);
    return rc;
}

static int cmd_info(const struct cli_opts *o)
{
    static const struct {
        clipcl_model_kind kind;
        const char *name;
        int total;
    } kinds[] = {{CLIPCL_CLIP_L14, "clip", 3},
                 {CLIPCL_STREETCLIP, "streetclip", 3},
                 {CLIPCL_GEOCLIP, "geoclip", 5}};
    char err[2048], dir[1024];
    clipcl_ctx *ctx;
    size_t k;
    int np, nm;

    (void)o;
    ctx = make_ctx(o, err, sizeof err);
    if (o->json) {
        printf("{\"version\":\"%s\",\"abi\":%d,", clipcl_version(),
               clipcl_abi_version());
        if (ctx) {
            printf("\"device\":");
            json_escape(stdout, clipcl_ctx_device_name(ctx));
            printf(",\"platform\":");
            json_escape(stdout, clipcl_ctx_platform_name(ctx));
            printf(",\"profile\":\"%s\",\"reason\":",
                   clipcl_profile_name(clipcl_ctx_profile(ctx)));
            json_escape(stdout, clipcl_ctx_profile_reason(ctx));
        }
        else
            printf("\"device\":null");
        printf(",\"models\":[");
    }
    else {
        printf("clipcl %s (ABI %d)\n", clipcl_version(), clipcl_abi_version());
        if (ctx)
            printf("device: %s [%s], profile %s (%s)\n",
                   clipcl_ctx_device_name(ctx), clipcl_ctx_platform_name(ctx),
                   clipcl_profile_name(clipcl_ctx_profile(ctx)),
                   clipcl_ctx_profile_reason(ctx));
        else
            printf("device: none (%s)\n", err);
        printf("models root: ");
        {
            char buf[1024];

            clipcl_default_models_dir(buf, sizeof buf);
            printf("%s\n", buf);
        }
    }
    for (k = 0; k < sizeof(kinds) / sizeof(kinds[0]); k++) {
        clipcl_models_present(kinds[k].kind, NULL, &np, &nm);
        clipcl_model_dir(kinds[k].kind, NULL, dir, sizeof dir);
        if (o->json) {
            printf("%s{\"kind\":\"%s\",\"dir\":", k ? "," : "", kinds[k].name);
            json_escape(stdout, dir);
            printf(",\"present\":%d,\"missing\":%d,\"total\":%d}", np, nm,
                   kinds[k].total);
        }
        else {
            printf("  %-11s %s  (%d/%d present%s)\n", kinds[k].name, dir, np,
                   kinds[k].total, nm ? ", run: clipcl fetch" : "");
        }
    }
    if (o->json)
        printf("]}\n");
    if (ctx)
        clipcl_ctx_destroy(ctx);
    return 0;
}

/* fetch: confirm big downloads on the terminal (the API asks through
 * this callback; 64 MiB and above by default). */
static int fetch_confirm(void *user, const char *path, long long total)
{
    char answer[16];

    (void)user;
    tty_clear();
    printf("Download %s (%.1f MiB)? [y/N] ", path,
           (double)total / (1024.0 * 1024.0));
    fflush(stdout);
    if (!fgets(answer, sizeof(answer), stdin))
        return 0;
    return answer[0] == 'y' || answer[0] == 'Y';
}

static void fetch_progress(void *user, double frac, const char *path)
{
    (void)user;
    if (pg.tty) {
        fprintf(stderr, "\rclipcl: %s: %5.1f%%", path, frac * 100.0);
        fflush(stderr);
    }
    mm_write(frac * 100.0, path, "running", 0);
}

static int cmd_fetch(const struct cli_opts *o, int argc, char **argv)
{
    static const struct {
        const char *name;
        clipcl_model_kind kind;
    } all[] = {{"clip", CLIPCL_CLIP_L14},
               {"geoclip", CLIPCL_GEOCLIP},
               {"streetclip", CLIPCL_STREETCLIP}};
    clipcl_fetch_options fo;
    char err[2048];
    int rc = 0, i, k;

    memset(&fo, 0, sizeof fo);
    fo.offline = o->offline;
    fo.yes = o->yes;
    /* Nothing is asked offline: the missing files are reported instead. */
    fo.confirm = (o->yes || o->offline) ? NULL : fetch_confirm;
    fo.progress = o->quiet ? NULL : fetch_progress;

    if (argc < 1) {
        /* the default set: clip + geoclip. StreetCLIP is optional
         * (CC-BY-NC-4.0) and only fetched when named. */
        for (k = 0; k < 2; k++) {
            printf("clipcl: fetching %s weights...\n", all[k].name);
            fflush(stdout);
            if (clipcl_models_fetch(NULL, all[k].kind, NULL, &fo, err,
                                    sizeof err) != 0) {
                fprintf(stderr, "clipcl: %s\n", err);
                rc = 1;
            }
        }
        return rc;
    }
    for (i = 0; i < argc; i++) {
        int found = -1;

        for (k = 0; k < 3; k++)
            if (strcmp(argv[i], all[k].name) == 0)
                found = k;
        if (found < 0) {
            fprintf(stderr,
                    "clipcl: unknown model <%s> (clip, streetclip, "
                    "geoclip)\n",
                    argv[i]);
            return 1;
        }
        printf("clipcl: fetching %s weights...\n", all[found].name);
        fflush(stdout);
        if (clipcl_models_fetch(NULL, all[found].kind, NULL, &fo, err,
                                sizeof err) != 0) {
            fprintf(stderr, "clipcl: %s\n", err);
            rc = 1;
        }
    }
    return rc;
}

static int cmd_selftest(const struct cli_opts *o)
{
    static const struct {
        clipcl_model_kind kind;
        const char *name;
    } kinds[] = {{CLIPCL_CLIP_L14, "clip"},
                 {CLIPCL_GEOCLIP, "geoclip"},
                 {CLIPCL_STREETCLIP, "streetclip"}};
    char err[2048];
    clipcl_ctx *ctx;
    size_t k;
    int fails = 0, np, nm;
    uint8_t dummy[8 * 8 * 3];
    float emb[768];

    printf("clipcl %s (ABI %d)\n", clipcl_version(), clipcl_abi_version());
    ctx = make_ctx(o, err, sizeof err);
    if (!ctx) {
        printf("  device: FAIL (%s)\n", err);
        return 1;
    }
    printf("  device: %s [%s], profile %s\n", clipcl_ctx_device_name(ctx),
           clipcl_ctx_platform_name(ctx),
           clipcl_profile_name(clipcl_ctx_profile(ctx)));
    memset(dummy, 128, sizeof dummy);
    for (k = 0; k < sizeof(kinds) / sizeof(kinds[0]); k++) {
        clipcl_model *m;

        clipcl_models_present(kinds[k].kind, NULL, &np, &nm);
        if (nm) {
            printf("  %-11s SKIP (%d/%d weights present)\n", kinds[k].name, np,
                   np + nm);
            continue;
        }
        m = clipcl_model_load(ctx, kinds[k].kind, NULL, err, sizeof err);
        if (!m) {
            printf("  %-11s FAIL (load: %s)\n", kinds[k].name, err);
            fails++;
            continue;
        }
        if (kinds[k].kind == CLIPCL_GEOCLIP) {
            /* the gallery build is minutes; loading is the check */
            printf("  %-11s ok (loaded)\n", kinds[k].name);
        }
        else {
            int rc =
                clipcl_image_embed(m, dummy, 8, 8, 3, 24, emb, err, sizeof err);

            printf("  %-11s %s (8x8 embed %s)\n", kinds[k].name,
                   rc == 0 ? "ok" : "FAIL", rc == 0 ? "succeeded" : err);
            if (rc != 0)
                fails++;
        }
        clipcl_model_free(m);
    }
    clipcl_ctx_destroy(ctx);
    if (fails) {
        printf("selftest: %d failure(s)\n", fails);
        return 1;
    }
    printf("selftest: OK\n");
    return 0;
}

/* ------------------------------------------------------------------------
 * main. */

int main(int argc, char **argv)
{
    static const struct option longopts[] = {{"model", 1, 0, 'm'},
                                             {"device", 1, 0, 'd'},
                                             {"profile", 1, 0, 'p'},
                                             {"precision", 1, 0, O_PRECISION},
                                             {"gallery", 1, 0, 'g'},
                                             {"top-k", 1, 0, 'k'},
                                             {"json", 0, 0, O_JSON},
                                             {"text", 0, 0, O_TEXT},
                                             {"no-download", 0, 0, 'n'},
                                             {"yes", 0, 0, 'y'},
                                             {"verbose", 0, 0, 'v'},
                                             {"quiet", 0, 0, 'q'},
                                             {"version", 0, 0, 'V'},
                                             {"help", 0, 0, 'h'},
                                             {0, 0, 0, 0}};
    struct cli_opts o;
    const char *command;
    int opt, tty;

    GDALAllRegister();
    memset(&o, 0, sizeof o);
    o.topk = 5;
    tty = isatty(STDERR_FILENO);

    while ((opt = getopt_long(argc, argv, "m:d:p:ng:k:yqvVh", longopts,
                              NULL)) != -1) {
        switch (opt) {
        case 'm':
            o.model = optarg;
            break;
        case 'd':
            o.device = optarg;
            break;
        case 'p':
            o.profile = optarg;
            break;
        case O_PRECISION:
            o.precision = optarg;
            break;
        case 'g':
            o.gallery = optarg;
            break;
        case 'k':
            o.topk = atoi(optarg);
            break;
        case O_JSON:
            o.json = 1;
            break;
        case O_TEXT:
            o.text_mode = 1;
            break;
        case 'n':
            o.offline = 1;
            break;
        case 'y':
            o.yes = 1;
            break;
        case 'v':
            o.verbose++;
            break;
        case 'q':
            o.quiet = 1;
            break;
        case 'V':
            printf("clipcl %s (libclipcl ABI %d)\n", clipcl_version(),
                   clipcl_abi_version());
            return 0;
        case 'h':
            usage(stdout);
            return 0;
        default:
            usage(stderr);
            return 1;
        }
    }
    if (optind >= argc) {
        usage(stderr);
        fprintf(stderr, "clipcl: no command\n");
        return 1;
    }
    command = argv[optind++];
    argc -= optind;
    argv += optind;

    mm_init(command, tty && !o.quiet && !o.json);
    if (strcmp(command, "geolocate") == 0)
        return cmd_geolocate(&o, argc, argv);
    if (strcmp(command, "rank") == 0)
        return cmd_rank(&o, argc, argv);
    if (strcmp(command, "embed") == 0)
        return cmd_embed(&o, argc, argv);
    if (strcmp(command, "info") == 0)
        return cmd_info(&o);
    if (strcmp(command, "fetch") == 0)
        return cmd_fetch(&o, argc, argv);
    if (strcmp(command, "selftest") == 0)
        return cmd_selftest(&o);
    fprintf(stderr, "clipcl: unknown command <%s>\n", command);
    usage(stderr);
    return 1;
}