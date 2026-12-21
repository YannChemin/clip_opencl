/* SPDX-License-Identifier: Unlicense
 * test_registry.c — P1: the pinned artifact table must be internally
 * consistent and must match every weight file present under the models
 * root ($CLIPCL_MODELS_DIR or $HOME/models). Missing files are reported;
 * set CLIPCL_REGISTRY_REQUIRE=1 to make them fatal. Skips (exit 77) when
 * the models root is absent. Hashing the two ~1.7 GB weights takes a
 * few seconds — that is the point of the test.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "registry.h"

#include "test_util.h"

int main(void)
{
    char root[1024], err[512];
    struct stat rst;
    const char *require;
    int i, j, k, present = 0, missing = 0, n;

    /* Table sanity. */
    n = clipcl_registry_count();
    CHECK_MSG(n == 24, "registry has %d entries, expected 24", n);
    for (i = 0; i < n; i++) {
        const clipcl_registry_entry *e = clipcl_registry_get(i);

        CHECK_MSG(e != NULL, "entry %d", i);
        if (!e)
            continue;
        CHECK_MSG(e->bytes > 0, "%s: bad size %lld", e->path, e->bytes);
        CHECK_MSG(strlen(e->sha256) == 64, "%s: sha256 length %zu", e->path,
                  strlen(e->sha256));
        for (j = 0; j < 64; j++)
            if (!isxdigit((unsigned char)e->sha256[j]))
                break;
        CHECK_MSG(j == 64, "%s: sha256 not lowercase hex", e->path);
        CHECK_MSG(strncmp(e->url, "https://", 8) == 0, "%s: bad url <%s>",
                  e->path, e->url);
        CHECK_MSG(e->optional == 0 || strcmp(e->model, "streetclip") == 0,
                  "%s: optional flag outside streetclip", e->path);
        for (k = 0; k < i; k++)
            CHECK_MSG(strcmp(clipcl_registry_get(k)->path, e->path) != 0,
                      "%s: duplicate path", e->path);
        CHECK_MSG(clipcl_registry_find(e->path) == e, "%s: find/get disagree",
                  e->path);
    }
    CHECK(clipcl_registry_find("no/such/file") == NULL);
    CHECK(clipcl_registry_get(-1) == NULL);
    CHECK(clipcl_registry_get(n) == NULL);

    /* Disk verification against the pins. */
    clipcl_test_models(root, sizeof root);
    if (stat(root, &rst) != 0 || !S_ISDIR(rst.st_mode))
        TEST_SKIP("models root not installed");

    CHECK_MSG(clipcl_registry_verify(root, &present, &missing, err,
                                     sizeof err) == 0,
              "%s", err);
    printf("registry: %d present, %d missing, of %d pinned\n", present,
           missing, n);
    require = getenv("CLIPCL_REGISTRY_REQUIRE");
    if (missing > 0 && require && *require && strcmp(require, "0") != 0) {
        fprintf(stderr,
                "FAIL: %d pinned file(s) missing and "
                "CLIPCL_REGISTRY_REQUIRE is set\n",
                missing);
        return 1;
    }
    return clipcl_test_done("test_registry");
}