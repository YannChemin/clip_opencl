/* SPDX-License-Identifier: Unlicense
 * wsrc.c — a weight file, safetensors or torch zip (P7).
 *
 * See wsrc.h. The dispatch is by magic: a torch zip starts with
 * PK\003\004, a safetensors file with an 8-byte little-endian header
 * length followed by JSON (whose first bytes are '{"'), so the two
 * cannot be confused. pth_open is fatal on a broken zip (as
 * everywhere else in this library); st_open reports recoverably.
 */
#include "wsrc.h"

#include <stdio.h>
#include <string.h>

#include "compat.h"
#include "pth_loader.h"
#include "safetensors.h"

struct clipcl_wsrc {
    int is_pth;
    struct pth_file pth;
    struct st_file st;
};

struct clipcl_wsrc *clipcl_wsrc_open(const char *path, char *err, size_t errsz)
{
    struct clipcl_wsrc *w;
    unsigned char sig[4];
    size_t got;
    FILE *f;

    if (!path) {
        snprintf(err, errsz, "wsrc: null path");
        return NULL;
    }
    f = fopen(path, "rb");
    if (!f) {
        snprintf(err, errsz, "wsrc: cannot open <%s>", path);
        return NULL;
    }
    got = fread(sig, 1, 4, f);
    fclose(f);
    if (got != 4) {
        snprintf(err, errsz, "wsrc: <%s> is too short", path);
        return NULL;
    }

    w = G_calloc(1, sizeof(*w));
    if (memcmp(sig, "PK\003\004", 4) == 0) {
        w->is_pth = 1;
        pth_open(&w->pth, path); /* fatal on a broken zip */
        return w;
    }
    if (st_open(&w->st, path, err, errsz) != 0) {
        G_free(w);
        return NULL;
    }
    return w;
}

const void *clipcl_wsrc_find(struct clipcl_wsrc *w, const char *name)
{
    if (!w)
        return NULL;
    if (w->is_pth)
        return pth_find(&w->pth, name);
    return st_find(&w->st, name);
}

long clipcl_wsrc_numel(struct clipcl_wsrc *w, const void *t)
{
    const struct st_tensor *s = t;
    long n = 1;
    int d;

    if (w->is_pth)
        return pth_numel(t);
    for (d = 0; d < s->ndim; d++)
        n *= s->shape[d];
    return n;
}

float *clipcl_wsrc_read_f32(struct clipcl_wsrc *w, const void *t)
{
    if (w->is_pth)
        return pth_read_f32(&w->pth, t);
    return st_read_f32(&w->st, t);
}

void clipcl_wsrc_close(struct clipcl_wsrc *w)
{
    if (!w)
        return;
    if (w->is_pth)
        pth_close(&w->pth);
    else
        st_close(&w->st);
    G_free(w);
}
