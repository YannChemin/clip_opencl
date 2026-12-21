/* SPDX-License-Identifier: Unlicense
 * clipcl — command line for libclipcl.
 *
 * P1: --version/--help only; the geolocation commands arrive with the
 * model APIs (P2+).
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <string.h>

#include "clipcl.h"

static void usage(void)
{
    printf("Usage: clipcl [OPTION]\n"
           "\n"
           "Options:\n"
           "  -h, --help      show this help and exit\n"
           "  -V, --version   show version and exit\n"
           "\n"
           "Model commands (embed, rank, geolocate) arrive with the\n"
           "OpenCL backend; weights live in $HOME/models (see TODO.md).\n");
}

int main(int argc, char **argv)
{
    int i;

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--version") == 0 || strcmp(argv[i], "-V") == 0) {
            printf("clipcl %s (libclipcl ABI %d)\n", clipcl_version(),
                   clipcl_abi_version());
            return 0;
        }
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            usage();
            return 0;
        }
        fprintf(stderr, "clipcl: unknown option <%s>\n", argv[i]);
        usage();
        return 1;
    }
    fprintf(stderr, "clipcl: nothing to do yet; try --help\n");
    return 1;
}