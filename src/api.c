/* SPDX-License-Identifier: Unlicense
 * api.c — public API entry points of libclipcl.
 *
 * P1: the version pair only. ctx/model/embed/geolocate land with the
 * OpenCL backend (P2+) and the model registry (P1 wiring).
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "clipcl.h"

const char *clipcl_version(void)
{
    return CLIPCL_VERSION;
}

int clipcl_abi_version(void)
{
    return CLIPCL_ABI_VERSION;
}