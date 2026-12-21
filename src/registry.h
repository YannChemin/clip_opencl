/* SPDX-License-Identifier: Unlicense */
#ifndef CLIPCL_REGISTRY_H
#define CLIPCL_REGISTRY_H

#include <stddef.h>

/* Pinned artifact table for every model file. Generated from
 * $HOME/models/clipcl-manifest.json on 2026-12-21 (do not hand-edit the
 * hashes); all URLs verified live the same day. StreetCLIP is
 * CC BY-NC 4.0: optional, never required, never redistributed. */
typedef struct {
    const char *model;  /* "geoclip", "clip" or "streetclip" */
    const char *path;   /* relative to the models root ($HOME/models) */
    long long bytes;    /* exact size in bytes */
    const char *sha256; /* 64 lowercase hex chars */
    const char *url;    /* fetch URL */
    int optional;       /* 1: a missing file is fine (streetclip only) */
} clipcl_registry_entry;

int clipcl_registry_count(void);
const clipcl_registry_entry *clipcl_registry_get(int i);
/* By models-root-relative path; NULL when unknown. */
const clipcl_registry_entry *clipcl_registry_find(const char *path);

/* Verify every entry present under root: size and sha256 must match the
 * pins. Missing files are skipped and counted. 0 when all present files
 * verify, -1 with err set on the first mismatch or IO problem. Hashing
 * the two ~1.7 GB weights makes this take a few seconds. */
int clipcl_registry_verify(const char *root, int *n_present, int *n_missing,
                           char *err, size_t errsz);

#endif /* CLIPCL_REGISTRY_H */