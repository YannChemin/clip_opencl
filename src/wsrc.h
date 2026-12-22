/* SPDX-License-Identifier: Unlicense
 * wsrc.h — a weight file, safetensors or torch zip (P7).
 *
 * The CLIP ViT-L/14 weights ship as safetensors (openai/clip-vit-large-
 * patch14), StreetCLIP's as a torch zip (geolocal/StreetCLIP
 * pytorch_model.bin); both hold the same 592 HF CLIPModel tensors
 * under the same names. The towers load through this one source so
 * they do not care which container the file is: the magic decides
 * (PK\003\004 -> torch zip, else safetensors).
 */
#ifndef CLIPCL_WSRC_H
#define CLIPCL_WSRC_H

#include <stddef.h>

/* An open weight file. The struct is opaque. */
struct clipcl_wsrc;

/* Open path as a weight source. Returns the source, or NULL with err
 * set when the file cannot be opened, is too short or is neither a
 * torch zip nor a safetensors file. */
struct clipcl_wsrc *clipcl_wsrc_open(const char *path, char *err, size_t errsz);

/* The tensor named name, or NULL when absent. The handle stays valid
 * until clipcl_wsrc_close. */
const void *clipcl_wsrc_find(struct clipcl_wsrc *w, const char *name);

/* Element count of a tensor handle (1 for a scalar). */
long clipcl_wsrc_numel(struct clipcl_wsrc *w, const void *t);

/* The tensor as a float32 host buffer (G_free), NULL when it cannot
 * be converted. Works for scalars: read the single element. */
float *clipcl_wsrc_read_f32(struct clipcl_wsrc *w, const void *t);

void clipcl_wsrc_close(struct clipcl_wsrc *w);

#endif /* CLIPCL_WSRC_H */
