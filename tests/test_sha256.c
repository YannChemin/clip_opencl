/* SPDX-License-Identifier: Unlicense
 * test_sha256.c — P1: SHA-256 against the FIPS 180-4 / NIST test vectors,
 * plus the file-hashing helper.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sha256.h"

#include "test_util.h"

static void kat(const char *msg, size_t n, const char *want)
{
    clipcl_sha256 c;
    unsigned char dig[32];
    char hex[65];

    clipcl_sha256_init(&c);
    clipcl_sha256_update(&c, msg, n);
    clipcl_sha256_final(&c, dig);
    clipcl_sha256_hex(dig, hex);
    CHECK_MSG(strcmp(hex, want) == 0, "\n     got  %s\n     want %s", hex,
              want);
}

int main(void)
{
    char err[512], hex[65];

    /* FIPS 180-4 / NIST CAVS vectors. */
    kat("", 0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    kat("abc", 3,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    kat("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", 56,
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    kat("abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno"
        "ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu", 112,
        "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1");
    {
        /* one million 'a' */
        clipcl_sha256 c;
        unsigned char dig[32], blk[1000];
        char hex[65];
        int i;

        memset(blk, 'a', sizeof blk);
        clipcl_sha256_init(&c);
        for (i = 0; i < 1000; i++)
            clipcl_sha256_update(&c, blk, sizeof blk);
        clipcl_sha256_final(&c, dig);
        clipcl_sha256_hex(dig, hex);
        CHECK_MSG(strcmp(hex,
                         "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39c"
                         "cc7112cd0") == 0,
                  "got %s", hex);
    }

    /* file helper: 56-byte vector written to disk */
    {
        char path[256];
        FILE *f;

        if (!clipcl_test_tmp("sha256-kat.txt", path, sizeof path))
            return 1;
        f = fopen(path, "wb");

        CHECK(f != NULL);
        if (f) {
            fwrite("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", 1,
                   56, f);
            fclose(f);
        }
        CHECK(clipcl_sha256_file(path, hex, err, sizeof err) == 0);
        CHECK_MSG(
            strcmp(hex,
                   "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db0"
                   "6c1") == 0,
            "got %s", hex);
        CHECK(clipcl_sha256_file("/no/such/file", hex, err, sizeof err) == -1);
        remove(path);
    }

    return clipcl_test_done("test_sha256");
}
