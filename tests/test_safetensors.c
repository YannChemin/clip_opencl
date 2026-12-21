/* SPDX-License-Identifier: Unlicense
 * test_safetensors.c — P1: safetensors loader against the pinned CLIP
 * ViT-L/14 weights ($HOME/models/geoclip/clip-vit-large-patch14/),
 * including the 0-dim logit_scale (golden 4.60517025 = ln 10000).
 * Skips (exit 77) when the weights are not installed.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compat.h"
#include "pth_loader.h"
#include "safetensors.h"

#include "test_util.h"

static jmp_buf jb;

static void expect(const struct st_file *sf, const char *name, int ndim,
                   const long *shape)
{
    const struct st_tensor *t = st_find(sf, name);
    int d;

    CHECK_MSG(t != NULL, "tensor <%s> missing", name);
    if (!t)
        return;
    CHECK_MSG(t->ndim == ndim, "<%s> rank %d, expected %d", name, t->ndim,
              ndim);
    for (d = 0; d < ndim && d < t->ndim; d++)
        CHECK_MSG(t->shape[d] == shape[d], "<%s> shape[%d] %ld, expected %ld",
                  name, d, t->shape[d], shape[d]);
}

int main(void)
{
    static const long s49408_768[2] = {49408, 768};
    static const long s768_768[2] = {768, 768};
    static const long s768_1024[2] = {768, 1024};
    static const long s1024[1] = {1024};
    char root[1024], path[4096], err[512];
    struct st_file sf;
    const struct st_tensor *t;
    float *v;

    clipcl_test_models(root, sizeof root);
    snprintf(path, sizeof path,
             "%s/geoclip/clip-vit-large-patch14/model.safetensors", root);
    if (!clipcl_test_fexists(path))
        TEST_SKIP("CLIP model.safetensors not installed");

    if (setjmp(jb)) {
        fprintf(stderr, "FAIL (fatal): %s\n", clipcl_errbuf);
        return 1;
    }
    clipcl_jmp = &jb;

    CHECK_MSG(st_open(&sf, path, err, sizeof err) == 0, "%s", err);
    printf("safetensors: %d tensor(s)\n", sf.ntensors);
    CHECK(sf.ntensors == 592);

    /* 0-dim fp32 logit_scale: the golden 4.60517025 (= ln 10000). */
    t = st_find(&sf, "logit_scale");
    CHECK_MSG(t != NULL, "logit_scale missing");
    if (t) {
        CHECK(t->ndim == 0);
        CHECK(t->dtype == PTH_F32);
        v = st_read_f32(&sf, t);
        CHECK(v != NULL);
        if (v) {
            printf("safetensors: logit_scale = %.8f\n", v[0]);
            CHECK_CLOSE(v[0], 4.60517025, 1e-6);
            G_free(v);
        }
    }

    expect(&sf, "text_model.embeddings.token_embedding.weight", 2,
           s49408_768);
    expect(&sf, "text_projection.weight", 2, s768_768);
    expect(&sf, "visual_projection.weight", 2, s768_1024);
    expect(&sf, "vision_model.pre_layrnorm.weight", 1, s1024);
    CHECK(st_find(&sf, "no/such/tensor") == NULL);

    st_close(&sf);
    return clipcl_test_done("test_safetensors");
}