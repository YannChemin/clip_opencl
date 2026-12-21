/* SPDX-License-Identifier: Unlicense
 * test_util.h — tiny CHECK helpers shared by the P1 unit tests.
 */
#ifndef CLIPCL_TEST_UTIL_H
#define CLIPCL_TEST_UTIL_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int clipcl_test_fails;

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            clipcl_test_fails++;                                          \
        }                                                                 \
    } while (0)

#define CHECK_MSG(cond, ...)                                              \
    do {                                                                  \
        if (!(cond)) {                                                    \
            fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
            fprintf(stderr, __VA_ARGS__);                                 \
            fputc('\n', stderr);                                          \
            clipcl_test_fails++;                                          \
        }                                                                 \
    } while (0)

#define CHECK_CLOSE(a, b, tol)                                            \
    do {                                                                  \
        double _a = (a), _b = (b), _t = (tol);                            \
        if (!(fabs(_a - _b) <= _t)) {                                     \
            fprintf(stderr, "FAIL %s:%d: |%s - %s| = |%.9g - %.9g| > %g\n", \
                    __FILE__, __LINE__, #a, #b, _a, _b, _t);              \
            clipcl_test_fails++;                                          \
        }                                                                 \
    } while (0)

#define TEST_SKIP(msg)                                                    \
    do {                                                                  \
        fprintf(stderr, "SKIP: %s\n", msg);                               \
        exit(77);                                                         \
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

static inline int clipcl_test_fexists(const char *path)
{
    FILE *f = fopen(path, "rb");

    if (f)
        fclose(f);
    return f != NULL;
}

#endif /* CLIPCL_TEST_UTIL_H */
