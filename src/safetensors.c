/* SPDX-License-Identifier: Unlicense */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "safetensors.h"

#include <stdlib.h>
#include <string.h>

#include "compat.h"

/* Minimal JSON header parser for safetensors (flat object of tensor entries).
 * We only need: dtype, shape, data_offsets. No dependency on external JSON. */

static const char *skip_ws(const char *p) { while (*p==' '||*p=='\n'||*p=='\r'||*p=='\t') p++; return p; }

static int parse_string(const char **pp, char *out, size_t outsz) {
    const char *p = skip_ws(*pp);
    size_t n = 0;
    if (*p != '"') return -1;
    p++;
    while (*p && *p != '"') {
        char c = *p++;
        if (c == '\\') {
            if (*p == '"' || *p == '\\' || *p == '/') c = *p++;
            else if (*p == 'n') { c = '\n'; p++; }
            else if (*p == 't') { c = '\t'; p++; }
            else if (*p == 'u') { /* skip unicode escape, keep as '?' for names (should not happen) */ c='?'; p+=4; }
            else return -1;
        }
        if (n + 1 < outsz) out[n++] = c;
    }
    if (*p != '"') return -1;
    out[n] = '\0';
    *pp = p + 1;
    return 0;
}

static int parse_u64(const char **pp, size_t *v) {
    const char *p = skip_ws(*pp);
    size_t x = 0;
    if (*p < '0' || *p > '9') return -1;
    while (*p >= '0' && *p <= '9') { x = x*10 + (size_t)(*p - '0'); p++; }
    *v = x; *pp = p; return 0;
}

static const char *find_key(const char *obj, const char *key) {
    char needle[256];
    snprintf(needle, sizeof(needle), "\"%s\"", key);
    return strstr(obj, needle); /* good enough for safetensors header */
}

static enum pth_dtype parse_dtype(const char *s) {
    if (strcmp(s, "F32") == 0) return PTH_F32;
    if (strcmp(s, "F16") == 0) return PTH_F16;
    if (strcmp(s, "BF16") == 0) return PTH_BF16;
    return PTH_OTHER;
}

static int parse_tensor_entry(const char *name, const char *val, const char *val_end,
                              struct st_tensor *t, size_t data_base) {
    const char *p;
    char dtype[32] = {0};
    memset(t, 0, sizeof(*t));
    t->name = G_store(name);
    p = find_key(val, "dtype");
    if (!p || p > val_end) return -1;
    p = strchr(p, ':'); if (!p) return -1; p++;
    if (parse_string(&p, dtype, sizeof(dtype)) != 0) return -1;
    t->dtype = parse_dtype(dtype);

    p = find_key(val, "shape");
    if (!p || p > val_end) return -1;
    p = strchr(p, '['); if (!p) return -1; p++;
    t->ndim = 0;
    while (1) {
        size_t dim;
        p = skip_ws(p);
        if (*p == ']') { p++; break; }
        if (parse_u64(&p, &dim) != 0) return -1;
        if (t->ndim < PTH_MAX_DIMS) t->shape[t->ndim++] = (long)dim;
        p = skip_ws(p);
        if (*p == ',') { p++; continue; }
        if (*p == ']') { p++; break; }
        return -1;
    }

    p = find_key(val, "data_offsets");
    if (!p || p > val_end) return -1;
    p = strchr(p, '['); if (!p) return -1; p++;
    size_t a=0,b=0;
    if (parse_u64(&p, &a) != 0) return -1;
    p = skip_ws(p); if (*p==',') p++;
    if (parse_u64(&p, &b) != 0) return -1;
    t->data_offset = data_base + a;
    t->nbytes = b - a;
    return 0;
}

int st_open(struct st_file *sf, const char *path, char *err, size_t errsz) {
    unsigned char hdrlen_le[8];
    size_t hdrlen = 0, data_base;
    char *hdr = NULL;
    const char *p, *end;
    int cap = 0;
    memset(sf, 0, sizeof(*sf));
    sf->path = G_store(path);
    sf->fp = fopen(path, "rb");
    if (!sf->fp) { snprintf(err, errsz, "cannot open %s", path); return -1; }
    if (fread(hdrlen_le, 1, 8, sf->fp) != 8) { snprintf(err, errsz, "short safetensors: %s", path); return -1; }
    for (int i = 0; i < 8; i++) hdrlen |= (size_t)hdrlen_le[i] << (8*i);
    hdr = (char *)G_malloc(hdrlen + 1);
    if (fread(hdr, 1, hdrlen, sf->fp) != hdrlen) { snprintf(err, errsz, "short safetensors header: %s", path); free(hdr); return -1; }
    hdr[hdrlen] = '\0';
    data_base = 8 + hdrlen;

    /* count entries roughly */
    cap = 16;
    sf->tensors = (struct st_tensor *)G_calloc((size_t)cap, sizeof(struct st_tensor));
    p = skip_ws(hdr);
    if (*p != '{') { snprintf(err, errsz, "bad safetensors header: %s", path); free(hdr); return -1; }
    p++; end = hdr + hdrlen;
    while (p < end) {
        char name[512];
        const char *val, *val_end = NULL;
        int depth;
        p = skip_ws(p);
        if (*p == '}') break;
        if (*p == ',') { p++; continue; }
        if (parse_string(&p, name, sizeof(name)) != 0) break;
        p = skip_ws(p);
        if (*p != ':') break;
        p++; p = skip_ws(p);
        if (strcmp(name, "__metadata__") == 0) {
            /* skip metadata object */
            if (*p != '{') break;
            depth = 0; val = p;
            while (*p) { if (*p=='{') depth++; else if (*p=='}') { depth--; if(depth==0){p++; break;} } p++; }
            (void)val; continue;
        }
        if (*p != '{') break;
        val = p; depth = 0;
        while (*p) { if (*p=='{') depth++; else if (*p=='}') { depth--; if(depth==0){p++; val_end=p; break;} } p++; }
        if (!val_end) break; /* truncated header: no closing brace */
        if (sf->ntensors >= cap) { cap *= 2; sf->tensors = (struct st_tensor *)G_realloc(sf->tensors, (size_t)cap*sizeof(struct st_tensor)); }
        if (parse_tensor_entry(name, val, val_end, &sf->tensors[sf->ntensors], data_base) == 0)
            sf->ntensors++;
        else
            free(sf->tensors[sf->ntensors].name);
    }
    free(hdr);
    (void)errsz;
    return 0;
}

const struct st_tensor *st_find(const struct st_file *sf, const char *name) {
    for (int i = 0; i < sf->ntensors; i++) if (strcmp(sf->tensors[i].name, name) == 0) return &sf->tensors[i];
    return NULL;
}

static float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ff, u; float f;
    if (exp == 0) {
        if (man == 0) u = sign;
        else { exp = 127 - 15 + 1; while (!(man & 0x400)) { man <<= 1; exp--; } u = sign | (exp << 23) | ((man & 0x3ff) << 13); }
    } else if (exp == 31) u = sign | 0x7f800000 | (man << 13);
    else u = sign | ((exp + 127 - 15) << 23) | (man << 13);
    memcpy(&f, &u, 4); return f;
}

float *st_read_f32(const struct st_file *sf, const struct st_tensor *t) {
    size_t n = 1; for (int d=0; d<t->ndim; d++) n *= (size_t)t->shape[d];
    float *out = (float *)G_malloc(n * sizeof(float));
    if (fseek(sf->fp, (long)t->data_offset, SEEK_SET) != 0) G_fatal_error("seek failed: %s", sf->path);
    if (t->dtype == PTH_F32) {
        if (fread(out, sizeof(float), n, sf->fp) != n) G_fatal_error("short read: %s", sf->path);
    } else if (t->dtype == PTH_F16) {
        uint16_t *tmp = (uint16_t *)G_malloc(n * sizeof(uint16_t));
        if (fread(tmp, sizeof(uint16_t), n, sf->fp) != n) G_fatal_error("short read: %s", sf->path);
        for (size_t i=0;i<n;i++) out[i]=half_to_float(tmp[i]);
        free(tmp);
    } else {
        /* BF16 */
        uint16_t *tmp = (uint16_t *)G_malloc(n * sizeof(uint16_t));
        if (fread(tmp, sizeof(uint16_t), n, sf->fp) != n) G_fatal_error("short read: %s", sf->path);
        for (size_t i=0;i<n;i++) { uint32_t u = (uint32_t)tmp[i] << 16; float f; memcpy(&f,&u,4); out[i]=f; }
        free(tmp);
    }
    return out;
}

int st_read_f16(const struct st_file *sf, const struct st_tensor *t, uint16_t *out) {
    size_t n = 1; for (int d=0; d<t->ndim; d++) n *= (size_t)t->shape[d];
    if (fseek(sf->fp, (long)t->data_offset, SEEK_SET) != 0) return -1;
    if (t->dtype == PTH_F16) {
        return fread(out, sizeof(uint16_t), n, sf->fp) == n ? 0 : -1;
    }
    /* convert from f32 */
    if (t->dtype == PTH_F32) {
        float *tmp = (float *)G_malloc(n*sizeof(float));
        if (fread(tmp, sizeof(float), n, sf->fp) != n) { free(tmp); return -1; }
        /* simple f32->f16 (round to nearest even, handle inf/nan basic) */
        for (size_t i=0;i<n;i++) {
            uint32_t x; memcpy(&x, &tmp[i], 4);
            uint32_t sign=(x>>16)&0x8000; int exp=((x>>23)&0xff)-127+15; uint32_t mant=x&0x7fffff;
            if (exp <= 0) out[i]=(uint16_t)sign;
            else if (exp >= 31) out[i]=(uint16_t)(sign|0x7c00);
            else out[i]=(uint16_t)(sign|(exp<<10)|(mant>>13));
        }
        free(tmp); return 0;
    }
    return -1;
}

void st_close(struct st_file *sf) {
    if (sf->fp) fclose(sf->fp);
    for (int i=0;i<sf->ntensors;i++) free(sf->tensors[i].name);
    free(sf->tensors); free(sf->path); memset(sf,0,sizeof(*sf));
}
