/* SPDX-License-Identifier: Unlicense */
#ifndef CLIPCL_SHA256_H
#define CLIPCL_SHA256_H

#include <stddef.h>
#include <stdint.h>

/* Self-contained SHA-256 (FIPS 180-4): verifies fetched weights and keys
 * the P6 gallery cache. No external crypto dependency. */
typedef struct {
    uint32_t h[8];
    uint64_t nbytes; /* total bytes fed so far */
    unsigned char buf[64];
    size_t buflen;
} clipcl_sha256;

void clipcl_sha256_init(clipcl_sha256 *c);
void clipcl_sha256_update(clipcl_sha256 *c, const void *data, size_t n);
void clipcl_sha256_final(clipcl_sha256 *c, unsigned char out[32]);

/* 64 lowercase hex chars + NUL. */
void clipcl_sha256_hex(const unsigned char dig[32], char out_hex[65]);

/* Hash a file: 0 on success, -1 with err set on an IO problem. */
int clipcl_sha256_file(const char *path, char out_hex[65], char *err,
                       size_t errsz);

#endif /* CLIPCL_SHA256_H */
