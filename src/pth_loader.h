/* SPDX-License-Identifier: Unlicense */

#ifndef I_COREGISTRATION_OPENCL_PTH_LOADER_H
#define I_COREGISTRATION_OPENCL_PTH_LOADER_H

#include <stdint.h>
#include <stdio.h>
#include <sys/types.h>

#define PTH_MAX_DIMS 8

/* Reserved name of the single mapping entry of a checkpoint whose root
 * pickle object is a bare tensor (torch.save of a plain tensor): the
 * file then has exactly one tensor, indexed under this name. */
#define PTH_BARE_NAME "<bare>"

/* PTH_OTHER: integer or boolean tensors (BatchNorm's num_batches_tracked
 * and the like), skipped when indexing the state_dict. */
enum pth_dtype { PTH_F32, PTH_F16, PTH_BF16, PTH_OTHER };

/* One tensor of a PyTorch state_dict, described by where its storage
 * lives inside the (uncompressed) zip archive and how it is strided
 * over that storage. */
struct pth_tensor {
    char *name;
    int ndim;
    long shape[PTH_MAX_DIMS];
    long stride[PTH_MAX_DIMS];
    long storage_offset; /* In elements. */
    enum pth_dtype dtype;
    off_t data_offset;    /* Byte offset of the storage in the file. */
    size_t storage_bytes; /* Byte size of the storage entry. */
};

struct pth_file {
    FILE *fp;
    char *path;
    int ntensors;
    struct pth_tensor *tensors;
};

/* Open a PyTorch checkpoint (torch.save zip format, stored entries) and
 * index its state_dict. Calls G_fatal_error() on any format problem. */
void pth_open(struct pth_file *pf, const char *path);

/* Return the tensor called name, or NULL if absent. */
const struct pth_tensor *pth_find(const struct pth_file *pf, const char *name);

/* Like pth_find(), but fatal if the tensor is missing or its shape does
 * not match the ndim leading entries of shape[] (-1 matches anything). */
const struct pth_tensor *pth_require(const struct pth_file *pf,
                                     const char *name, int ndim,
                                     const long *shape);

/* Remove prefix from the names of the tensors that start with it
 * (wrappers such as Lightning's "matcher.model."); returns their number. */
int pth_strip_prefix(struct pth_file *pf, const char *prefix);

long pth_numel(const struct pth_tensor *t);

/* Total storage bytes of the tensors whose names start with prefix. */
double pth_bytes(const struct pth_file *pf, const char *prefix);

/* Read a tensor as a newly allocated, C-contiguous float32 array. */
float *pth_read_f32(const struct pth_file *pf, const struct pth_tensor *t);

/* Read a 0-dim or 1-element tensor as one float (e.g. GeoCLIP's
 * logit_scale, the whole content of a bare-tensor checkpoint). */
float pth_read_scalar_f32(const struct pth_file *pf, const struct pth_tensor *t);

/* IEEE binary16 conversion, round to nearest even: the shared core of
 * the fp16-on-load paths (weights run as half in the OpenCL kernels). */
uint16_t pth_f32_to_f16(float f);

/* Read a tensor as IEEE binary16 into out (pth_numel(t) elements):
 * F32 and BF16 sources are converted, F16 round-trips exactly. Returns
 * the element count, or -1 for a non-floating dtype. */
int pth_read_f16(const struct pth_file *pf, const struct pth_tensor *t,
                 uint16_t *out);

void pth_close(struct pth_file *pf);

#endif /* I_COREGISTRATION_OPENCL_PTH_LOADER_H */
