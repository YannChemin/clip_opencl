/* SPDX-License-Identifier: Unlicense */
#ifndef CLIPCL_COMPAT_H
#define CLIPCL_COMPAT_H
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <setjmp.h>

extern _Thread_local jmp_buf *clipcl_jmp;
extern _Thread_local char clipcl_errbuf[512];

/* A fatal error of the call in progress: back to the innermost guard (the
 * public API always sets one, see api.c), with the message in
 * clipcl_errbuf. abort() is left for internal code run without a guard. */
_Noreturn static inline void clipcl_fatal(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(clipcl_errbuf, sizeof(clipcl_errbuf), fmt, ap);
    va_end(ap);
    if (clipcl_jmp) longjmp(*clipcl_jmp, 1);
    fprintf(stderr, "clipcl: %s\n", clipcl_errbuf);
    abort();
}
static inline void *clipcl_malloc(size_t n) {
    void *p = malloc(n);
    if (!p) clipcl_fatal("out of memory");
    return p;
}
static inline void *clipcl_calloc(size_t n, size_t s) {
    void *p = calloc(n, s);
    if (!p) clipcl_fatal("out of memory");
    return p;
}
static inline void *clipcl_realloc(void *p, size_t n) {
    void *q = realloc(p, n);
    if (!q) clipcl_fatal("out of memory");
    return q;
}
static inline char *clipcl_store(const char *s) {
    char *p = strdup(s ? s : "");
    if (!p) clipcl_fatal("out of memory");
    return p;
}
#define G_malloc(n) clipcl_malloc(n)
#define G_calloc(n,s) clipcl_calloc((n),(s))
#define G_realloc(p,n) clipcl_realloc((p),(n))
#define G_free(p) free(p)
#define G_store(s) clipcl_store(s)
#define G_fatal_error(...) clipcl_fatal(__VA_ARGS__)
#define G_verbose_message(...) ((void)0)
#define _(s) (s)
static inline void progress_bytes(size_t n) { (void)n; }
#endif
