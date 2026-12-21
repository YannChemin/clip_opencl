/* SPDX-License-Identifier: Unlicense */
#ifndef CLIPCL_DOWNLOAD_H
#define CLIPCL_DOWNLOAD_H

#include <stddef.h>

/* Options for clipcl_fetch_file(); every field optional (NULL opts =
 * defaults: network allowed, progress on stderr, no confirmation). */
typedef struct {
    int offline; /* never touch the network ($CLIPCL_OFFLINE=1 / --no-download) */
    int quiet;   /* no progress output */
    int yes;     /* skip the confirm() question */
    /* Ask before downloading files of at least this many bytes: <0 never,
     * 0 the 64 MiB default, >0 that threshold. */
    long long ask_at;
    /* Return 1 to download, 0 to skip (the file stays missing; this is
     * not an error). Called once per file before any network activity. */
    int (*confirm)(void *user, const char *path, long long total_bytes);
    /* frac in [0, 1]; called at a few Hz and once at 1.0. */
    void (*progress)(void *user, double frac, const char *path);
    void *user;
} clipcl_fetch_opts;

/* Ensure url is downloaded to path:
 * - path present with expected_size bytes and sha256_hex (when given)
 *   verified: return 0 without touching the network;
 * - path present but wrong: renamed to <path>.corrupt (never deleted),
 *   then treated as missing;
 * - offline (opts->offline or $CLIPCL_OFFLINE) and path missing: -1, no
 *   network is ever started;
 * - otherwise GET into <path>.part (resumed when present and the server
 *   honours Range), checked against expected_size and sha256_hex, then
 *   renamed into place. A lock file makes concurrent processes wait for
 *   each other; missing parent folders are created.
 * Returns 0 when path is in place (or confirm() declined), -1 with err
 * set otherwise. The .part of a failed transfer is kept so the next
 * call resumes it. */
int clipcl_fetch_file(const char *url, const char *path,
                      long long expected_size, const char *sha256_hex,
                      const clipcl_fetch_opts *opts, char *err, size_t errsz);

#endif /* CLIPCL_DOWNLOAD_H */
