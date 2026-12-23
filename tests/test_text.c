/* SPDX-License-Identifier: Unlicense
 * test_text.c — P5: the BPE tokenizer and the text tower.
 *
 * The tokenizer is checked against the golden ids of the five
 * reference prompts (text_input_ids.npy, exact) and against the
 * synthetic cases of tests/ref/make_text_synth.py (truncation,
 * contractions, digits, punctuation, pre-composed non-ASCII:
 * text_ids_cases.npy, exact). The tower runs on the golden ids and
 * compares, against the goldens and the synthetic block dumps:
 *  - the outputs of blocks 0, 5 and 11 of the first prompt (after
 *    both residuals), relative L2 <= 1e-4 (TODO section 6);
 *  - the 768-float embeddings of all five prompts, cosine >= 0.9999.
 * Then the same embeddings with precision=fp16 (weights stored as
 * half): the embedding cosine >= 0.999 is the spec'd tolerance for
 * that path. Skips (exit 77) without the weights or an OpenCL device.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "npy.h"
#include "ops.h"
#include "test_util.h"
#include "text.h"
#include "tokenizer.h"

#ifndef CLIPCL_SRC_DIR
#define CLIPCL_SRC_DIR "."
#endif
#define GOLDEN_DIR CLIPCL_SRC_DIR "/tests/ref/golden"
#define SYNTH_DIR CLIPCL_SRC_DIR "/tests/ref/synth"

/* The five reference prompts (tests/ref/golden/meta.json). */
static const char *prompts[] = {
    "a photo of a street",          "a photo of a beach",
    "a photo of a mountain",        "Paris, France",
    "New York City, United States",
};
#define NPROMPTS ((int)(sizeof(prompts) / sizeof(prompts[0])))

/* The tokenizer cases, in the order of tests/ref/make_text_synth.py. */
static const char *cases[] = {
    "a photo of a street with many cars and people walking along the "
    "sidewalk near the beach at sunset with mountains in the background "
    "and birds flying over the ocean waves on a clear sunny day in the "
    "city of lights and shadows where the water meets the sand and the "
    "sky turns gold and red while the clouds drift slowly over the "
    "horizon and the wind carries the sound of the waves to the shore "
    "where children play and families gather to watch the sun go down "
    "behind the distant hills and valleys filled with trees and flowers "
    "of every color under the warm evening light of a long summer day",
    "don't stop believin', we'll keep it going",
    "room 42, gate 7, exit 13!",
    "caf\303\251 \346\227\245\346\234\254\350\252\236", /* café 日本語 */
    "Paris, France \342\200\224 a beautiful city!",     /* — em dash */
};
#define NCASES ((int)(sizeof(cases) / sizeof(cases[0])))

static const int cap_blocks[] = {0, 5, 11};
#define NCAP ((int)(sizeof(cap_blocks) / sizeof(cap_blocks[0])))

/* Tokenizer: every sequence must be exact against the reference. */
static int check_ids(struct clipcl_bpe *tk, const char *const *texts, int n,
                     const struct npy_array *ref, const char *what)
{
    char msg[256];
    int fails_before = clipcl_test_fails, p, j;

    if (!ref->is_i8 || ref->ndim != 2 || ref->shape[0] != n ||
        ref->shape[1] != CLIPCL_TEXT_CONTEXT) {
        fprintf(stderr, "FAIL %s: unexpected reference shape\n", what);
        clipcl_test_fails++;
        return 1;
    }
    for (p = 0; p < n; p++) {
        int ids[CLIPCL_TEXT_CONTEXT], bad = 0;
        const int64_t *row =
            (const int64_t *)ref->data + (size_t)p * CLIPCL_TEXT_CONTEXT;

        if (clipcl_bpe_tokenize(tk, texts[p], ids, msg, sizeof msg) !=
            CLIPCL_TEXT_CONTEXT) {
            fprintf(stderr, "FAIL %s [%d]: %s\n", what, p, msg);
            clipcl_test_fails++;
            continue;
        }
        for (j = 0; j < CLIPCL_TEXT_CONTEXT; j++)
            if (ids[j] != (int)row[j])
                bad++;
        CHECK_MSG(bad == 0, "%s [%d]: %d of %d ids differ from the reference",
                  what, p, bad, CLIPCL_TEXT_CONTEXT);
    }
    return clipcl_test_fails != fails_before;
}

/* One precision pass: the tower on the golden ids, embeddings of all
 * five prompts (cosine >= cos_tol), and — fp32 only, the first prompt
 * — the blocks 0, 5, 11 against the synthetic dumps (relative L2 <=
 * 1e-4). Returns the number of failures of this pass. */
static int check_tower(struct ops *o, const char *st_path,
                       const struct npy_array *ids_ref,
                       const struct npy_array *emb_ref,
                       const struct npy_array *block_ref, double cos_tol,
                       int with_blocks)
{
    struct clipcl_text *t;
    float *embed, *got[NCAP];
    char msg[256];
    int fails_before = clipcl_test_fails, p, i, j;
    double worst = 0.0, worst_cos = 1.0;

    t = clipcl_text_load(o, st_path, msg, sizeof msg);
    if (!t) {
        fprintf(stderr, "FAIL: %s\n", msg);
        clipcl_test_fails++;
        return 1;
    }
    embed = malloc(CLIPCL_TEXT_WIDTH * sizeof(float));
    for (i = 0; i < NCAP; i++)
        got[i] = malloc((size_t)CLIPCL_TEXT_CONTEXT * CLIPCL_TEXT_WIDTH *
                        sizeof(float));
    if (!embed || !got[0]) {
        fprintf(stderr, "FAIL: out of memory\n");
        clipcl_test_fails++;
        return 1;
    }
    for (p = 0; p < NPROMPTS; p++) {
        int row[CLIPCL_TEXT_CONTEXT];
        int ncap = with_blocks && p == 0 ? NCAP : 0;
        double c;

        for (j = 0; j < CLIPCL_TEXT_CONTEXT; j++)
            row[j] =
                (int)((const int64_t *)
                          ids_ref->data)[(size_t)p * CLIPCL_TEXT_CONTEXT + j];
        if (clipcl_text_run(t, row, CLIPCL_TEXT_CONTEXT, embed,
                            ncap ? cap_blocks : NULL, ncap ? got : NULL, ncap,
                            msg, sizeof msg) != 0) {
            fprintf(stderr, "FAIL prompt %d: %s\n", p, msg);
            clipcl_test_fails++;
            continue;
        }
        c = clipcl_test_cosine(
            embed, (const float *)emb_ref->data + (size_t)p * CLIPCL_TEXT_WIDTH,
            CLIPCL_TEXT_WIDTH);
        if (c < worst_cos)
            worst_cos = c;
        CHECK_MSG(c >= cos_tol, "prompt %d: cosine %.6f < %.4f", p, c, cos_tol);
        if (ncap) {
            for (i = 0; i < NCAP; i++) {
                double r = clipcl_test_rel_l2(got[i], block_ref[i].data,
                                              block_ref[i].nelem);

                if (r > worst)
                    worst = r;
                CHECK_MSG(r <= 1e-4, "block %d: relative L2 %.3e > 1e-4",
                          cap_blocks[i], r);
            }
        }
    }
    if (with_blocks)
        printf("  fp32: block relative L2 %.2e, worst embedding cosine %.6f\n",
               worst, worst_cos);
    else
        printf("  fp16: worst embedding cosine %.6f\n", worst_cos);
    free(embed);
    for (i = 0; i < NCAP; i++)
        free(got[i]);
    clipcl_text_free(t);
    return clipcl_test_fails != fails_before;
}

int main(void)
{
    char root[512], st_path[768], vocab_path[768], merges_path[768];
    char ids_path[768], emb_path[768], cases_path[768], block_path[768];
    char err[512], msg[256];
    struct clipcl_bpe *tk;
    struct npy_array ids_ref, cases_ref, emb_ref, block_ref[NCAP];
    struct ocl_backend ocl, ocl_h;
    struct ops ops, opsh;
    const char *why = NULL;
    int i, tok_ok = 1;

    clipcl_test_models(root, sizeof(root));
    snprintf(st_path, sizeof(st_path),
             "%s/geoclip/clip-vit-large-patch14/model.safetensors", root);
    snprintf(vocab_path, sizeof(vocab_path),
             "%s/geoclip/clip-vit-large-patch14/vocab.json", root);
    snprintf(merges_path, sizeof(merges_path),
             "%s/geoclip/clip-vit-large-patch14/merges.txt", root);
    snprintf(ids_path, sizeof(ids_path), GOLDEN_DIR "/text_input_ids.npy");
    snprintf(emb_path, sizeof(emb_path), GOLDEN_DIR "/text_embeddings.npy");
    snprintf(cases_path, sizeof(cases_path), SYNTH_DIR "/text_ids_cases.npy");
    if (!clipcl_test_fexists(st_path) || !clipcl_test_fexists(vocab_path) ||
        !clipcl_test_fexists(merges_path) || !clipcl_test_fexists(ids_path) ||
        !clipcl_test_fexists(emb_path) || !clipcl_test_fexists(cases_path))
        TEST_SKIP("text weights, vocab or golden ids missing");
    for (i = 0; i < NCAP; i++) {
        snprintf(block_path, sizeof(block_path), SYNTH_DIR "/text_block_%d.npy",
                 cap_blocks[i]);
        if (!clipcl_test_fexists(block_path))
            TEST_SKIP("synthetic text block dumps missing");
    }

    /* --- The tokenizer, exact against the reference ids. --- */
    tk = clipcl_bpe_load(vocab_path, merges_path, msg, sizeof msg);
    if (!tk) {
        fprintf(stderr, "FAIL: %s\n", msg);
        return 1;
    }
    if (npy_load(ids_path, &ids_ref, msg, sizeof msg) != 0) {
        fprintf(stderr, "FAIL: %s\n", msg);
        return 1;
    }
    tok_ok &= !check_ids(tk, prompts, NPROMPTS, &ids_ref, "golden prompts");
    npy_free(&ids_ref);
    if (npy_load(cases_path, &cases_ref, msg, sizeof msg) != 0) {
        fprintf(stderr, "FAIL: %s\n", msg);
        return 1;
    }
    tok_ok &= !check_ids(tk, cases, NCASES, &cases_ref, "synthetic cases");
    npy_free(&cases_ref);
    clipcl_bpe_free(tk);
    if (!tok_ok)
        return clipcl_test_done("test_text");
    printf("tokenizer: %d prompts and %d cases exact\n", NPROMPTS, NCASES);

    /* --- The tower, fp32 then fp16 weights. --- */
    if (ocl_init(&ocl, clipcl_test_device(), -1, 0, &why, err, sizeof err) != 0)
        TEST_SKIP(err);
    printf("device: %s [%s], profile %s (%s)\n", ocl.device_name,
           ocl.platform_name, ocl_arch_name(ocl.arch), why);
    if (npy_load(ids_path, &ids_ref, msg, sizeof msg) != 0 ||
        npy_load(emb_path, &emb_ref, msg, sizeof msg) != 0) {
        fprintf(stderr, "FAIL: %s\n", msg);
        return 1;
    }
    if (!emb_ref.is_f32 || emb_ref.ndim != 2 || emb_ref.shape[0] != NPROMPTS ||
        emb_ref.shape[1] != CLIPCL_TEXT_WIDTH) {
        fprintf(stderr, "FAIL: unexpected text_embeddings shape\n");
        clipcl_test_fails++;
        return 1;
    }
    for (i = 0; i < NCAP; i++) {
        snprintf(block_path, sizeof(block_path), SYNTH_DIR "/text_block_%d.npy",
                 cap_blocks[i]);
        if (npy_load(block_path, &block_ref[i], msg, sizeof msg) != 0) {
            fprintf(stderr, "FAIL: %s\n", msg);
            return 1;
        }
        if (!block_ref[i].is_f32 || block_ref[i].ndim != 2 ||
            block_ref[i].shape[0] != CLIPCL_TEXT_CONTEXT ||
            block_ref[i].shape[1] != CLIPCL_TEXT_WIDTH) {
            fprintf(stderr, "FAIL: unexpected text_block_%d shape\n",
                    cap_blocks[i]);
            clipcl_test_fails++;
            return 1;
        }
    }
    ops_init(&ops, &ocl);
    check_tower(&ops, st_path, &ids_ref, &emb_ref, block_ref, 0.9999, 1);
    ops_free(&ops);
    ocl_free(&ocl);

    if (ocl_init(&ocl_h, clipcl_test_device(), -1, 1, &why, err, sizeof err) ==
        0) {
        printf("fp16-weight device: %s [%s]\n", ocl_h.device_name,
               ocl_h.platform_name);
        ops_init(&opsh, &ocl_h);
        check_tower(&opsh, st_path, &ids_ref, &emb_ref, block_ref, 0.999, 0);
        ops_free(&opsh);
        ocl_free(&ocl_h);
    }
    else
        printf("note: fp16-weight program unavailable (%s)\n", err);
    npy_free(&ids_ref);
    npy_free(&emb_ref);
    for (i = 0; i < NCAP; i++)
        npy_free(&block_ref[i]);

    if (getenv("CLIPCL_PROFILE_KERNELS") && *getenv("CLIPCL_PROFILE_KERNELS") &&
        strcmp(getenv("CLIPCL_PROFILE_KERNELS"), "0") != 0)
        ops_report();
    return clipcl_test_done("test_text");
}