/* SPDX-License-Identifier: Unlicense
 * test_util.h — tiny CHECK helpers shared by the P1 unit tests.
 */
#ifndef CLIPCL_TEST_UTIL_H
#define CLIPCL_TEST_UTIL_H

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int clipcl_test_fails;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            clipcl_test_fails++;                                               \
        }                                                                      \
    } while (0)

#define CHECK_MSG(cond, ...)                                                   \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond);    \
            fprintf(stderr, __VA_ARGS__);                                      \
            fputc('\n', stderr);                                               \
            clipcl_test_fails++;                                               \
        }                                                                      \
    } while (0)

#define CHECK_CLOSE(a, b, tol)                                                 \
    do {                                                                       \
        double _a = (a), _b = (b), _t = (tol);                                 \
        if (!(fabs(_a - _b) <= _t)) {                                          \
            fprintf(stderr, "FAIL %s:%d: |%s - %s| = |%.9g - %.9g| > %g\n",    \
                    __FILE__, __LINE__, #a, #b, _a, _b, _t);                   \
            clipcl_test_fails++;                                               \
        }                                                                      \
    } while (0)

#define TEST_SKIP(msg)                                                         \
    do {                                                                       \
        fprintf(stderr, "SKIP: %s\n", msg);                                    \
        exit(77);                                                              \
    } while (0)

static inline int clipcl_test_done(const char *name)
{
    if (clipcl_test_fails) {
        fprintf(stderr, "%s: %d failure(s)\n", name, clipcl_test_fails);
        return 1;
    }
    printf("%s: OK\n", name);
    return 0;
}

/* Device selection for the tests: $CLIPCL_TEST_DEVICE when set, else
 * NULL (auto). Lets a run force one backend — pocl on a machine without
 * a GPU, or the dGPU on a server shared with a desktop. */
static inline const char *clipcl_test_device(void)
{
    const char *d = getenv("CLIPCL_TEST_DEVICE");

    return d && *d ? d : NULL;
}

/* A writable scratch path: $TMPDIR (or /tmp), the pid and the name, so a
 * test runs on any machine and two runs never collide. NULL when the
 * name does not fit. */
static inline const char *clipcl_test_tmp(const char *name, char *buf,
                                          size_t sz)
{
    const char *root = getenv("TMPDIR");
    int n;

    if (!root || !*root)
        root = "/tmp";
    n = snprintf(buf, sz, "%s/clipcl-test-%ld-%s", root, (long)getpid(), name);
    return (n >= 0 && (size_t)n < sz) ? buf : NULL;
}

/* A writable scratch directory under $TMPDIR (or /tmp), named with the
 * pid and created (0700). NULL when it cannot be made. */
static inline const char *clipcl_test_tmpdir(const char *name, char *buf,
                                             size_t sz)
{
    const char *root = getenv("TMPDIR");
    int n;

    if (!root || !*root)
        root = "/tmp";
    n = snprintf(buf, sz, "%s/clipcl-test-%ld-%s", root, (long)getpid(), name);
    if (n < 0 || (size_t)n >= sz)
        return NULL;
    if (mkdir(buf, 0700) != 0 && errno != EEXIST)
        return NULL;
    return buf;
}

/* Models root: $CLIPCL_MODELS_DIR when set, else $HOME/models. */
static inline const char *clipcl_test_models(char *buf, size_t sz)
{
    const char *env = getenv("CLIPCL_MODELS_DIR");

    if (env && *env)
        snprintf(buf, sz, "%s", env);
    else
        snprintf(buf, sz, "%s/models", getenv("HOME") ? getenv("HOME") : ".");
    return buf;
}

/* relative L2 of got against ref, over n floats */
static inline double clipcl_test_rel_l2(const float *got, const float *ref,
                                        size_t n)
{
    double num = 0.0, den = 0.0;
    size_t i;

    for (i = 0; i < n; i++) {
        double d = (double)got[i] - (double)ref[i];

        num += d * d;
        den += (double)ref[i] * (double)ref[i];
    }
    if (den == 0.0)
        return num > 0.0 ? INFINITY : 0.0;
    return sqrt(num / den);
}

/* cosine of a against b, over n floats */
static inline double clipcl_test_cosine(const float *a, const float *b,
                                        size_t n)
{
    double dot = 0.0, na = 0.0, nb = 0.0;
    size_t i;

    for (i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    if (na == 0.0 || nb == 0.0)
        return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static inline int clipcl_test_fexists(const char *path)
{
    FILE *f = fopen(path, "rb");

    if (f)
        fclose(f);
    return f != NULL;
}

#endif /* CLIPCL_TEST_UTIL_H */
