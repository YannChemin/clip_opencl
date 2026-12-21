/* SPDX-License-Identifier: Unlicense
 * compat.c — definitions behind compat.h's thread-local error channel.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "compat.h"

_Thread_local jmp_buf *clipcl_jmp;
_Thread_local char clipcl_errbuf[512];
