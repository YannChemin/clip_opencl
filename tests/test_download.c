/* SPDX-License-Identifier: Unlicense
 * test_download.c — P1: clipcl_fetch_file() without any real network:
 * the transfer itself runs over a local file:// URL, everything else is
 * the guard logic (offline gate, confirm gate, corrupt-file handling,
 * sha256 verification, progress callback).
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "download.h"
#include "sha256.h"

#include "test_util.h"

/* Scratch files under $TMPDIR (or /tmp), named with the pid: the test
 * runs on any machine and two runs never collide. Filled in main(). */
static char src_path[512], dst_dir[512], dst_path[512];
#define SRC src_path
#define DST dst_path

static long long fsize(const char *path)
{
    struct stat st;

    return stat(path, &st) == 0 ? (long long)st.st_size : -1;
}

/* size of DST plus a suffix (".corrupt", ".part", ...) */
static long long fsize_dst(const char *suffix)
{
    char path[600];

    snprintf(path, sizeof path, "%s%s", DST, suffix);
    return fsize(path);
}

static void unlink_dst(const char *suffix)
{
    char path[600];

    snprintf(path, sizeof path, "%s%s", DST, suffix);
    unlink(path);
}

static void cleanup_dst(void)
{
    unlink(DST);
    unlink_dst(".part");
    unlink_dst(".corrupt");
    unlink_dst(".lock");
}

static int confirm_yes(void *user, const char *path, long long bytes)
{
    (void)user;
    (void)path;
    (void)bytes;
    return 1;
}

static int confirm_no(void *user, const char *path, long long bytes)
{
    (void)user;
    (void)path;
    (void)bytes;
    return 0;
}

static int progress_calls;
static double progress_last;

static void on_progress(void *user, double frac, const char *path)
{
    (void)user;
    (void)path;
    progress_calls++;
    progress_last = frac;
}

int main(void)
{
    char err[512], hex[65], url[600], root[320];
    long long size;
    clipcl_fetch_opts opts;

    if (!clipcl_test_tmpdir("dl", root, sizeof root)) {
        fprintf(stderr, "test_download: no scratch directory\n");
        return 1;
    }
    snprintf(SRC, sizeof(SRC), "%s/src.bin", root);
    snprintf(DST, sizeof(DST), "%s/dir/dst.bin", root);
    snprintf(dst_dir, sizeof(dst_dir), "%s/dir", root);
    mkdir(dst_dir, 0777); /* test 1 writes before fetch() makes parents */

    /* Source payload + its pinned hash. */
    {
        FILE *f = fopen(SRC, "wb");

        CHECK(f != NULL);
        if (!f)
            return 1;
        fputs("clipcl download test payload 0123456789", f);
        fclose(f);
    }
    CHECK(clipcl_sha256_file(SRC, hex, err, sizeof err) == 0);
    size = fsize(SRC);
    CHECK(size > 0);
    snprintf(url, sizeof url, "file://%s", SRC);
    cleanup_dst();

    /* 1. Correct file in place: no network at all, even offline. */
    {
        FILE *f = fopen(DST, "wb");

        CHECK(f != NULL);
        fputs("clipcl download test payload 0123456789", f);
        fclose(f);
        setenv("CLIPCL_OFFLINE", "1", 1);
        memset(&opts, 0, sizeof opts);
        opts.quiet = 1;
        CHECK_MSG(clipcl_fetch_file(url, DST, size, hex, &opts, err,
                                    sizeof err) == 0,
                  "%s", err);
        unsetenv("CLIPCL_OFFLINE");
    }

    /* 2. Missing file + offline: refused, no network started. */
    cleanup_dst();
    setenv("CLIPCL_OFFLINE", "1", 1);
    memset(&opts, 0, sizeof opts);
    opts.quiet = 1;
    CHECK_MSG(clipcl_fetch_file(url, DST, size, hex, &opts, err,
                                sizeof err) == -1,
              "expected refusal while offline");
    CHECK_MSG(strstr(err, "disabled") != NULL, "err was: %s", err);
    CHECK(fsize(DST) < 0);
    unsetenv("CLIPCL_OFFLINE");

    /* 3. Confirm declines: not an error, file stays missing. */
    memset(&opts, 0, sizeof opts);
    opts.quiet = 1;
    opts.ask_at = 1; /* ask for anything */
    opts.confirm = confirm_no;
    CHECK_MSG(clipcl_fetch_file(url, DST, size, hex, &opts, err,
                                sizeof err) == 0,
              "%s", err);
    CHECK(fsize(DST) < 0);

    /* 4. Confirm accepts + real file:// transfer, with progress. */
    memset(&opts, 0, sizeof opts);
    opts.quiet = 1;
    opts.ask_at = 1;
    opts.confirm = confirm_yes;
    opts.progress = on_progress;
    CHECK_MSG(clipcl_fetch_file(url, DST, size, hex, &opts, err,
                                sizeof err) == 0,
              "%s", err);
    CHECK(fsize(DST) == size);
    CHECK(clipcl_sha256_file(DST, hex, err, sizeof err) == 0);
    CHECK_MSG(progress_calls > 0, "no progress callback");
    CHECK_MSG(progress_last > 0.0 && progress_last <= 1.0, "frac %g",
              progress_last);

    /* 5. Wrong bytes in place: moved aside to .corrupt, then offline
     *    refusal (the re-download cannot start). */
    cleanup_dst();
    {
        FILE *f = fopen(DST, "wb");

        CHECK(f != NULL);
        fputs("wrong payload of exactly the same len!!", f);
        fclose(f);
    }
    CHECK(fsize(DST) == size);
    setenv("CLIPCL_OFFLINE", "1", 1);
    memset(&opts, 0, sizeof opts);
    opts.quiet = 1;
    CHECK_MSG(clipcl_fetch_file(url, DST, size, hex, &opts, err,
                                sizeof err) == -1,
              "expected refusal after corrupt file");
    unsetenv("CLIPCL_OFFLINE");
    CHECK(fsize(DST) < 0);
    CHECK_MSG(fsize_dst(".corrupt") == size,
              "corrupt file was not kept aside");

    /* 6. Right size, wrong sha256: same treatment. */
    cleanup_dst();
    {
        FILE *f = fopen(DST, "wb");
        int i;

        CHECK(f != NULL);
        for (i = 0; i < (int)size; i++)
            fputc('x', f);
        fclose(f);
    }
    setenv("CLIPCL_OFFLINE", "1", 1);
    memset(&opts, 0, sizeof opts);
    opts.quiet = 1;
    CHECK_MSG(clipcl_fetch_file(url, DST, size, hex, &opts, err,
                                sizeof err) == -1,
              "expected refusal on sha256 mismatch");
    unsetenv("CLIPCL_OFFLINE");
    CHECK(fsize(DST) < 0);
    CHECK(fsize_dst(".corrupt") == size);

    cleanup_dst();
    unlink(SRC);
    rmdir(dst_dir);
    rmdir(root);
    return clipcl_test_done("test_download");
}