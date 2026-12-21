/* SPDX-License-Identifier: Unlicense */
#ifndef CLIPCL_SAFETENSORS_H
#define CLIPCL_SAFETENSORS_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "pth_loader.h" /* reuse pth_dtype, PTH_MAX_DIMS */

struct st_tensor {
    char *name;
    int ndim;
    long shape[PTH_MAX_DIMS];
    enum pth_dtype dtype;
    size_t data_offset; /* absolute byte offset in file */
    size_t nbytes;
};

struct st_file {
    FILE *fp;
    char *path;
    int ntensors;
    struct st_tensor *tensors;
};

int st_open(struct st_file *sf, const char *path, char *err, size_t errsz);
const struct st_tensor *st_find(const struct st_file *sf, const char *name);
float *st_read_f32(const struct st_file *sf, const struct st_tensor *t);
int st_read_f16(const struct st_file *sf, const struct st_tensor *t, uint16_t *out);
void st_close(struct st_file *sf);

#endif
