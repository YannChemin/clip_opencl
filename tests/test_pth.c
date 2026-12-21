/* SPDX-License-Identifier: Unlicense
 * test_pth.c — P1: torch .pth loader against the pinned GeoCLIP weights
 * ($HOME/models/clipcl-manifest.json), including the bare single-tensor
 * checkpoint case (logit_scale_weights.pth = torch.save of one 0-dim
 * tensor). Skips (exit 77) when the weights are not installed.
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

#include "test_util.h"

static jmp_buf jb;

static void expect(const struct pth_file *pf, const char *name, int ndim,
                   const long *shape)
{
    const struct pth_tensor *t = pth_find(pf, name);
    int d;

    CHECK_MSG(t != NULL, "tensor <%s> missing in %s", name, pf->path);
    if (!t)
        return;
    CHECK_MSG(t->ndim == ndim, "<%s> rank %d, expected %d", name, t->ndim,
              ndim);
    for (d = 0; d < ndim && d < t->ndim; d++)
        CHECK_MSG(t->shape[d] == shape[d], "<%s> shape[%d] %ld, expected %ld",
                  name, d, t->shape[d], shape[d]);
}

static void test_bare(const char *root)
{
    char path[4096];
    struct pth_file pf;
    const struct pth_tensor *t;
    float v;

    snprintf(path, sizeof path, "%s/geoclip/logit_scale_weights.pth", root);
    if (!clipcl_test_fexists(path))
        TEST_SKIP("logit_scale_weights.pth not installed");

    pth_open(&pf, path);
    printf("bare: %d tensor(s)\n", pf.ntensors);
    CHECK(pf.ntensors == 1);
    t = pth_find(&pf, PTH_BARE_NAME);
    CHECK_MSG(t != NULL, "bare tensor not indexed as %s", PTH_BARE_NAME);
    if (t) {
        printf("bare: <%s> ndim %d numel %ld dtype %d\n", t->name, t->ndim,
               pth_numel(t), (int)t->dtype);
        CHECK(t->dtype == PTH_F32);
        CHECK(t->ndim <= 1);
        CHECK(pth_numel(t) == 1);
        v = pth_read_scalar_f32(&pf, t);
        printf("bare: logit_scale = %.7f\n", v);
        CHECK_CLOSE(v, 3.6810348, 1e-4);
    }
    pth_close(&pf);
}

static void test_location_encoder(const char *root)
{
    static const long b_rff[2] = {256, 2};
    static const long w1024_512[2] = {1024, 512};
    static const long v1024[1] = {1024};
    static const long w1024[2] = {1024, 1024};
    static const long w512_1024[2] = {512, 1024};
    static const long v512[1] = {512};
    char path[4096], name[128];
    struct pth_file pf;
    int i;

    snprintf(path, sizeof path, "%s/geoclip/location_encoder_weights.pth",
             root);
    if (!clipcl_test_fexists(path))
        TEST_SKIP("location_encoder_weights.pth not installed");

    pth_open(&pf, path);
    printf("location_encoder: %d tensor(s)\n", pf.ntensors);
    /* Three GPS capsule location encoders (LocEnc0..2): capsule.0.b holds
     * the 256 x 2 RFF sin/cos pairs, capsule.{1,3,5} the MLP layers, and
     * head.0 projects to the 512-d location feature. */
    CHECK(pf.ntensors == 27);
    for (i = 0; i < 3; i++) {
        snprintf(name, sizeof name, "LocEnc%d.capsule.0.b", i);
        expect(&pf, name, 2, b_rff);
        snprintf(name, sizeof name, "LocEnc%d.capsule.1.weight", i);
        expect(&pf, name, 2, w1024_512);
        snprintf(name, sizeof name, "LocEnc%d.capsule.1.bias", i);
        expect(&pf, name, 1, v1024);
        snprintf(name, sizeof name, "LocEnc%d.capsule.3.weight", i);
        expect(&pf, name, 2, w1024);
        snprintf(name, sizeof name, "LocEnc%d.capsule.3.bias", i);
        expect(&pf, name, 1, v1024);
        snprintf(name, sizeof name, "LocEnc%d.capsule.5.weight", i);
        expect(&pf, name, 2, w1024);
        snprintf(name, sizeof name, "LocEnc%d.capsule.5.bias", i);
        expect(&pf, name, 1, v1024);
        snprintf(name, sizeof name, "LocEnc%d.head.0.weight", i);
        expect(&pf, name, 2, w512_1024);
        snprintf(name, sizeof name, "LocEnc%d.head.0.bias", i);
        expect(&pf, name, 1, v512);
    }
    pth_close(&pf);
}

static void test_image_encoder_mlp(const char *root)
{
    static const long w768[2] = {768, 768};
    static const long v768[1] = {768};
    static const long w512_768[2] = {512, 768};
    static const long v512[1] = {512};
    char path[4096];
    struct pth_file pf;

    snprintf(path, sizeof path, "%s/geoclip/image_encoder_mlp_weights.pth",
             root);
    if (!clipcl_test_fexists(path))
        TEST_SKIP("image_encoder_mlp_weights.pth not installed");

    pth_open(&pf, path);
    printf("image_encoder_mlp: %d tensor(s)\n", pf.ntensors);
    CHECK(pf.ntensors == 4);
    expect(&pf, "0.weight", 2, w768);
    expect(&pf, "0.bias", 1, v768);
    expect(&pf, "2.weight", 2, w512_768);
    expect(&pf, "2.bias", 1, v512);
    pth_close(&pf);
}

/* Reference decoder for the property test below. */
static float half_to_float(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ff, u;
    float f;

    if (exp == 0) {
        if (man == 0)
            u = sign;
        else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400)) {
                man <<= 1;
                exp--;
            }
            u = sign | (exp << 23) | ((man & 0x3ff) << 13);
        }
    } else if (exp == 31)
        u = sign | 0x7f800000 | (man << 13);
    else
        u = sign | ((exp + 127 - 15) << 23) | (man << 13);
    memcpy(&f, &u, 4);
    return f;
}

static void test_f16(const char *root)
{
    static const long w768[2] = {768, 768};
    char logit_path[4096], mlp_path[4096];
    struct pth_file pf;
    const struct pth_tensor *t;
    uint16_t *h;
    float *v;
    long n, i;
    int bad;

    /* Known conversions: they pin the rounding behaviour. */
    CHECK_MSG(pth_f32_to_f16(0.0f) == 0x0000, "zero");
    CHECK_MSG(pth_f32_to_f16(1.0f) == 0x3c00, "one");
    CHECK_MSG(pth_f32_to_f16(-4.0f) == 0xc400, "minus four");
    CHECK_MSG(pth_f32_to_f16(0.5f) == 0x3800, "half");
    CHECK_MSG(pth_f32_to_f16(65504.0f) == 0x7bff, "largest half");
    CHECK_MSG(pth_f32_to_f16(65520.0f) == 0x7c00, "ties-to-even -> inf");
    CHECK_MSG(pth_f32_to_f16(1.0f / 16777216.0f) == 0x0001,
              "smallest subnormal");

    snprintf(logit_path, sizeof logit_path,
             "%s/geoclip/logit_scale_weights.pth", root);
    snprintf(mlp_path, sizeof mlp_path,
             "%s/geoclip/image_encoder_mlp_weights.pth", root);
    if (!clipcl_test_fexists(logit_path) && !clipcl_test_fexists(mlp_path))
        TEST_SKIP("no GeoCLIP .pth weights installed");

    /* logit_scale through the half reader. */
    if (clipcl_test_fexists(logit_path)) {
        pth_open(&pf, logit_path);
        t = pth_find(&pf, PTH_BARE_NAME);
        CHECK(t != NULL);
        if (t) {
            h = G_malloc(sizeof(*h));
            CHECK_MSG(pth_read_f16(&pf, t, h) == 1, "scalar read");
            printf("f16: logit_scale as half 0x%04x -> %.7f\n", h[0],
                   half_to_float(h[0]));
            CHECK_CLOSE(half_to_float(h[0]), 3.6810348, 1e-3);
            G_free(h);
        }
        pth_close(&pf);
    }

    /* Whole-tensor property on a real weight matrix: every half decodes
     * back within 2^-9 relative (2^-11 is the rounding bound; the slack
     * covers the subnormal floor) of the float32 original. */
    if (clipcl_test_fexists(mlp_path)) {
        pth_open(&pf, mlp_path);
        t = pth_require(&pf, "0.weight", 2, w768);
        n = pth_numel(t);
        v = pth_read_f32(&pf, t);
        h = G_malloc((size_t)n * sizeof(*h));
        CHECK_MSG(pth_read_f16(&pf, t, h) == (int)n, "tensor read");
        for (i = 0, bad = 0; i < n; i++) {
            double err = fabs((double)half_to_float(h[i]) - (double)v[i]);

            if (err > fabs((double)v[i]) * 0.002 + 3e-8)
                bad++;
        }
        printf("f16: 0.weight %ld halves, %d beyond tolerance\n", n, bad);
        CHECK(bad == 0);
        G_free(v);
        G_free(h);
        pth_close(&pf);
    }
}

int main(void)
{
    char root[1024];

    clipcl_test_models(root, sizeof root);
    if (setjmp(jb)) {
        fprintf(stderr, "FAIL (fatal): %s\n", clipcl_errbuf);
        return 1;
    }
    clipcl_jmp = &jb;

    test_bare(root);
    test_location_encoder(root);
    test_image_encoder_mlp(root);
    test_f16(root);
    return clipcl_test_done("test_pth");
}
