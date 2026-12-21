/* SPDX-License-Identifier: Unlicense
 * download.c — first-run weight fetching with libcurl: resumable
 * (.part + HTTP Range), sha256-verified, atomic rename, locked against
 * concurrent runs, offline-guarded. Port of sam3_opencl/src/download.c
 * to the house 0/-1 + err-buffer style, with sha256 verification and a
 * confirmation gate added.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <curl/curl.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "clipcl.h"
#include "download.h"
#include "sha256.h"

#define CLIPCL_ASK_DEFAULT (64LL * 1024 * 1024)

static long long file_size(const char *path)
{
    struct stat st;

    return stat(path, &st) == 0 && S_ISREG(st.st_mode)
               ? (long long)st.st_size
               : -1;
}

/* mkdir -p of the folder holding path: 0 ok, -1 + err. */
static int make_parent(const char *path, char *err, size_t errsz)
{
    char *dir = strdup(path), *p;
    int rc = 0;

    if (!dir) {
        if (err && errsz)
            snprintf(err, errsz, "out of memory");
        return -1;
    }
    if (!(p = strrchr(dir, '/'))) {
        free(dir);
        return 0;
    }
    *p = '\0';
    for (p = dir + 1; *p; p++) {
        if (*p != '/')
            continue;
        *p = '\0';
        if (mkdir(dir, 0777) != 0 && errno != EEXIST) {
            snprintf(err, errsz, "unable to create folder <%s>: %s", dir,
                     strerror(errno));
            rc = -1;
            break;
        }
        *p = '/';
    }
    if (rc == 0 && mkdir(dir, 0777) != 0 && errno != EEXIST) {
        snprintf(err, errsz, "unable to create folder <%s>: %s", dir,
                 strerror(errno));
        rc = -1;
    }
    free(dir);
    return rc;
}

static int offline_requested(const clipcl_fetch_opts *opts)
{
    const char *e = getenv("CLIPCL_OFFLINE");

    return (opts && opts->offline) || (e && *e && strcmp(e, "0") != 0);
}

/* 1 when path is present with the expected size and (given) sha256. */
static int present_ok(const char *path, long long expected, const char *sha)
{
    long long n = file_size(path);

    if (n < 0)
        return 0;
    if (expected > 0 && n != expected)
        return 0;
    if (!sha)
        return 1;
    {
        char hex[65];

        return clipcl_sha256_file(path, hex, NULL, 0) == 0 &&
               strcasecmp(hex, sha) == 0;
    }
}

struct xfer {
    long long offset, total; /* Bytes already on disk, expected size. */
    double last;             /* Last progress timestamp (monotonic s). */
    const clipcl_fetch_opts *opts;
    const char *path;
};

static double monotonic(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static int on_xferinfo(void *data, curl_off_t dltotal, curl_off_t dlnow,
                       curl_off_t ultotal, curl_off_t ulnow)
{
    struct xfer *x = (struct xfer *)data;
    long long done = x->offset + (long long)dlnow;
    long long total = x->total > 0 ? x->total
                                   : x->offset + (long long)dltotal;
    double now = monotonic(), frac;

    (void)ultotal;
    (void)ulnow;
    if (total <= 0)
        return 0;
    frac = (double)done / (double)total;
    if (now - x->last < 0.25 && frac < 1.0)
        return 0;
    x->last = now;
    if (x->opts && x->opts->progress)
        x->opts->progress(x->opts->user, frac, x->path);
    else if (!(x->opts && x->opts->quiet))
        fprintf(stderr, "\r%s: %3.0f%% (%lld/%lld MB)", x->path, frac * 100.0,
                done >> 20, total >> 20), fflush(stderr);
    return 0;
}

/* One HTTP attempt into part (appended when have > 0). Returns the CURL
 * code; the HTTP status and the curl error text go out via the pointers. */
static CURLcode transfer_once(const char *url, const char *part,
                              long long have, const struct xfer *x,
                              const clipcl_fetch_opts *opts, const char *path,
                              long *status, char *cerr)
{
    struct xfer prog = *x;
    CURL *curl;
    CURLcode rc;
    FILE *fp;

    fp = fopen(part, have ? "ab" : "wb");
    if (!fp) {
        snprintf(cerr, CURL_ERROR_SIZE, "unable to write <%s>: %s", part,
                 strerror(errno));
        *status = 0;
        return CURLE_WRITE_ERROR;
    }
    if (have > 0 && !(opts && opts->quiet))
        fprintf(stderr, "resuming <%s> at %lld MiB...\n", path, have >> 20);

    curl = curl_easy_init();
    if (!curl) {
        fclose(fp);
        snprintf(cerr, CURL_ERROR_SIZE, "unable to initialize libcurl");
        *status = 0;
        return CURLE_FAILED_INIT;
    }
    prog.offset = have;
    cerr[0] = '\0';
    curl_easy_setopt(curl, CURLOPT_URL, url);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, fp);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_FAILONERROR, 1L);
    curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, cerr);
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "libclipcl/" CLIPCL_VERSION);
    if (have > 0)
        curl_easy_setopt(curl, CURLOPT_RESUME_FROM_LARGE, (curl_off_t)have);
    /* Give up on a stalled transfer: below 1 KiB/s for a minute. */
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1024L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, 60L);
    curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, on_xferinfo);
    curl_easy_setopt(curl, CURLOPT_XFERINFODATA, &prog);
    rc = curl_easy_perform(curl);
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, status);
    curl_easy_cleanup(curl);
    if (fclose(fp) != 0 && rc == CURLE_OK) {
        snprintf(cerr, CURL_ERROR_SIZE, "unable to write <%s>: %s", part,
                 strerror(errno));
        rc = CURLE_WRITE_ERROR;
    }
    return rc;
}

static pthread_once_t curl_once = PTHREAD_ONCE_INIT;
static void curl_init_once(void) { curl_global_init(CURL_GLOBAL_DEFAULT); }

int clipcl_fetch_file(const char *url, const char *path,
                      long long expected_size, const char *sha256_hex,
                      const clipcl_fetch_opts *opts, char *err, size_t errsz)
{
    char *part = NULL, *lock = NULL, *corrupt = NULL;
    long long have;
    CURLcode rc;
    long status = 0;
    char cerr[CURL_ERROR_SIZE];
    struct xfer x = {0, expected_size, 0, opts, path};
    int lfd, attempt;

    if (!url || !path || !err)
        return -1;

    /* Already in place? */
    if (present_ok(path, expected_size, sha256_hex))
        return 0;
    /* Present but wrong: keep the bytes aside, never delete them. */
    if (file_size(path) >= 0) {
        if (asprintf(&corrupt, "%s.corrupt", path) < 0 ||
            rename(path, corrupt) != 0) {
            snprintf(err, errsz, "unable to move aside <%s>: %s", path,
                     strerror(errno));
            free(corrupt);
            return -1;
        }
        if (!(opts && opts->quiet))
            fprintf(stderr, "note: <%s> did not verify; kept as <%s>\n", path,
                    corrupt);
    }

    /* Ask first (sizes printed by the progress line). */
    if (opts && opts->confirm && !opts->yes) {
        long long thr = opts->ask_at > 0
                            ? opts->ask_at
                            : opts->ask_at == 0 ? CLIPCL_ASK_DEFAULT : -1;
        int ask = thr < 0 ? 0 : expected_size > 0 ? expected_size >= thr : 1;

        if (ask && !opts->confirm(opts->user, path, expected_size))
            return 0; /* Declined: not an error, the file stays missing. */
    }

    /* Offline guard: nothing below this point touches the network. */
    if (offline_requested(opts)) {
        snprintf(err, errsz,
                 "<%s> is missing and downloading is disabled "
                 "(CLIPCL_OFFLINE=1 / --no-download): place the file there "
                 "or fetch it once while online",
                 path);
        return -1;
    }

    if (make_parent(path, err, errsz) != 0)
        return -1;
    if (asprintf(&part, "%s.part", path) < 0 ||
        asprintf(&lock, "%s.lock", path) < 0) {
        snprintf(err, errsz, "out of memory");
        free(part);
        free(lock);
        free(corrupt);
        return -1;
    }

    lfd = open(lock, O_RDWR | O_CREAT, 0666);
    if (lfd < 0) {
        snprintf(err, errsz, "unable to write in the folder of <%s>: %s", path,
                 strerror(errno));
        free(part);
        free(lock);
        free(corrupt);
        return -1;
    }
    if (flock(lfd, LOCK_EX | LOCK_NB) != 0) {
        if (!(opts && opts->quiet))
            fprintf(stderr, "waiting for another process downloading <%s>...\n",
                    path);
        if (flock(lfd, LOCK_EX) != 0) {
            snprintf(err, errsz, "unable to lock <%s>: %s", lock,
                     strerror(errno));
            close(lfd);
            free(part);
            free(lock);
            free(corrupt);
            return -1;
        }
    }
    /* Another process may have completed it meanwhile. */
    if (present_ok(path, expected_size, sha256_hex)) {
        close(lfd);
        unlink(lock);
        free(part);
        free(lock);
        free(corrupt);
        return 0;
    }

    pthread_once(&curl_once, curl_init_once);
    rc = CURLE_OK;
    for (attempt = 0;; attempt++) {
        have = attempt ? 0 : file_size(part);
        if (have < 0 || (expected_size > 0 && have >= expected_size))
            have = 0;
        rc = transfer_once(url, part, have, &x, opts, path, &status, cerr);
        /* A 200 where a Range was requested: the server ignored it. */
        if (rc == CURLE_OK && have > 0 && status == 200) {
            unlink(part);
            continue;
        }
        break;
    }
    if (rc != CURLE_OK) {
        if (rc == CURLE_RANGE_ERROR)
            unlink(part); /* The server cannot resume: start over next time. */
        if (status == 401 || status == 403)
            snprintf(err, errsz,
                     "access to <%s> was refused (HTTP %ld): the model is "
                     "gated; check that access was granted",
                     url, status);
        else
            snprintf(err, errsz,
                     "download of <%s> failed: %s (HTTP %ld; partial file "
                     "kept in <%s>, the next call resumes it)",
                     url, cerr[0] ? cerr : curl_easy_strerror(rc), status,
                     part);
        close(lfd);
        unlink(lock);
        free(part);
        free(lock);
        free(corrupt);
        return -1;
    }
    if (!(opts && opts->quiet))
        fprintf(stderr, "\r%s: done\n", path);

    /* Size, then sha256, then atomic publish. */
    have = file_size(part);
    if (expected_size > 0 && have != expected_size) {
        unlink(part);
        snprintf(err, errsz, "download of <%s> has %lld bytes instead of "
                             "%lld; removed",
                 url, have, expected_size);
        close(lfd);
        unlink(lock);
        free(part);
        free(lock);
        free(corrupt);
        return -1;
    }
    if (sha256_hex) {
        char hex[65];

        if (clipcl_sha256_file(part, hex, err, errsz) != 0) {
            unlink(part);
            close(lfd);
            unlink(lock);
            free(part);
            free(lock);
            free(corrupt);
            return -1;
        }
        if (strcasecmp(hex, sha256_hex) != 0) {
            unlink(part); /* Corrupt bytes must not survive to be resumed. */
            snprintf(err, errsz,
                     "sha256 mismatch for <%s> (got %s, want %s); removed",
                     path, hex, sha256_hex);
            close(lfd);
            unlink(lock);
            free(part);
            free(lock);
            free(corrupt);
            return -1;
        }
    }
    if (rename(part, path) != 0) {
        snprintf(err, errsz, "unable to rename <%s> to <%s>: %s", part, path,
                 strerror(errno));
        close(lfd);
        unlink(lock);
        free(part);
        free(lock);
        free(corrupt);
        return -1;
    }
    close(lfd);
    unlink(lock);
    free(part);
    free(lock);
    free(corrupt);
    return 0;
}
