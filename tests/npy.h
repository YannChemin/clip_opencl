/* SPDX-License-Identifier: Unlicense
 * npy.h — minimal .npy reader for the test suite: little-endian,
 * C-order, float32 ("<f4"), int64 ("<i8") or uint8 ("|u1") arrays up to
 * 8 dimensions. Enough for the P0 golden dumps (tests/ref/golden) and
 * the synthetic P3/P5 references (tests/ref/synth); v1.0 (16-bit) and
 * v2.0/v3.0 (32/64-bit) headers are accepted.
 */
#ifndef CLIPCL_TEST_NPY_H
#define CLIPCL_TEST_NPY_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct npy_array {
    void *data; /* malloc'd, C-order */
    size_t nelem;
    int ndim;
    int shape[8];
    int is_f32; /* 1: float32, 0: uint8 or int64 */
    int is_i8;  /* 1: int64 */
};

static inline void npy_free(struct npy_array *a)
{
    free(a->data);
    a->data = NULL;
}

static inline uint64_t npy_rd64(const unsigned char *p)
{
    return (uint64_t)p[0] | ((uint64_t)p[1] << 8) | ((uint64_t)p[2] << 16) |
           ((uint64_t)p[3] << 24) | ((uint64_t)p[4] << 32) |
           ((uint64_t)p[5] << 40) | ((uint64_t)p[6] << 48) |
           ((uint64_t)p[7] << 56);
}

/* Load path into a. Returns 0 on success, -1 with msg set otherwise. */
static inline int npy_load(const char *path, struct npy_array *a, char *msg,
                           size_t msgsz)
{
    FILE *f;
    unsigned char prefix[10];
    uint64_t hdrlen;
    char *hdr;
    char *p, *q;
    size_t esz;

    a->data = NULL;
    f = fopen(path, "rb");
    if (!f) {
        snprintf(msg, msgsz, "cannot open %s", path);
        return -1;
    }
    if (fread(prefix, 1, 10, f) != 10 || memcmp(prefix, "\x93NUMPY", 6) != 0) {
        snprintf(msg, msgsz, "%s: not a .npy file", path);
        fclose(f);
        return -1;
    }
    if (prefix[6] == 1) {
        hdrlen = (uint64_t)prefix[8] | ((uint64_t)prefix[9] << 8);
    }
    else if (prefix[6] == 2 || prefix[6] == 3) {
        unsigned char h8[8];
        if (fread(h8, 1, 8, f) != 8) {
            snprintf(msg, msgsz, "%s: truncated header length", path);
            fclose(f);
            return -1;
        }
        hdrlen = npy_rd64(h8);
    }
    else {
        snprintf(msg, msgsz, "%s: unsupported .npy version %d", path,
                 prefix[6]);
        fclose(f);
        return -1;
    }
    if (hdrlen == 0 || hdrlen > (1u << 20)) {
        snprintf(msg, msgsz, "%s: bad header length %llu", path,
                 (unsigned long long)hdrlen);
        fclose(f);
        return -1;
    }
    hdr = malloc((size_t)hdrlen + 1);
    if (!hdr || fread(hdr, 1, (size_t)hdrlen, f) != (size_t)hdrlen) {
        snprintf(msg, msgsz, "%s: cannot read header", path);
        free(hdr);
        fclose(f);
        return -1;
    }
    hdr[hdrlen] = '\0';

    a->is_i8 = 0;
    if (strstr(hdr, "'|u1'")) {
        a->is_f32 = 0;
        esz = 1;
    }
    else if (strstr(hdr, "'<f4'")) {
        a->is_f32 = 1;
        esz = 4;
    }
    else if (strstr(hdr, "'<i8'")) {
        a->is_f32 = 0;
        a->is_i8 = 1;
        esz = 8;
    }
    else {
        snprintf(msg, msgsz, "%s: unsupported dtype (need |u1, <f4 or <i8)",
                 path);
        free(hdr);
        fclose(f);
        return -1;
    }
    if (strstr(hdr, "'fortran_order': True")) {
        snprintf(msg, msgsz, "%s: Fortran order not supported", path);
        free(hdr);
        fclose(f);
        return -1;
    }
    p = strstr(hdr, "'shape'");
    if (!p) {
        snprintf(msg, msgsz, "%s: no shape in header", path);
        free(hdr);
        fclose(f);
        return -1;
    }
    q = strchr(p, '(');
    if (!q) {
        snprintf(msg, msgsz, "%s: malformed shape", path);
        free(hdr);
        fclose(f);
        return -1;
    }
    a->ndim = 0;
    a->nelem = 1;
    p = q + 1;
    for (;;) {
        while (*p == ' ' || *p == ',') {
            p++;
        }
        if (*p == ')') {
            break;
        }
        if (a->ndim >= 8) {
            snprintf(msg, msgsz, "%s: more than 8 dimensions", path);
            free(hdr);
            fclose(f);
            return -1;
        }
        if (*p < '0' || *p > '9') {
            snprintf(msg, msgsz, "%s: malformed shape", path);
            free(hdr);
            fclose(f);
            return -1;
        }
        a->shape[a->ndim++] = (int)strtol(p, &p, 10);
        if (a->shape[a->ndim - 1] <= 0) {
            snprintf(msg, msgsz, "%s: bad shape dimension", path);
            free(hdr);
            fclose(f);
            return -1;
        }
        a->nelem *= (size_t)a->shape[a->ndim - 1];
    }
    free(hdr);

    a->data = malloc(a->nelem * esz);
    if (!a->data) {
        snprintf(msg, msgsz, "%s: out of memory", path);
        return -1;
    }
    if (fread(a->data, esz, (size_t)a->nelem, f) != a->nelem) {
        snprintf(msg, msgsz, "%s: truncated data", path);
        npy_free(a);
        fclose(f);
        return -1;
    }
    fclose(f);
    return 0;
}

#endif /* CLIPCL_TEST_NPY_H */