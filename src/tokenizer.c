/* SPDX-License-Identifier: Unlicense
 * tokenizer.c — the CLIP byte-pair encoding tokenizer (P5).
 *
 * A port of tests/ref/make_reference.py:SimpleCLIPTokenizer (the
 * tokenizer the P0 golden ids were produced with) and of the merge
 * loop of sam3_opencl/src/tokenizer.c (same author, Unlicense):
 *
 *   lower().strip(), then the pre-tokenizing pattern
 *   "<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|
 *    [\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+": the two special tokens (the
 *   reference's cache answers them without a BPE pass), the seven
 *   contractions, letter runs, single digits, runs of other
 *   non-space characters;
 *   each pre-token through bytes_to_unicode, the BPE merge loop
 *   (minimum-rank pair, every occurrence merged), vocab lookup.
 *
 * Fidelity for non-ASCII text is documented in tokenizer.h: bytes
 * >= 0x80 are letter-class, ASCII-only case folding, no ftfy.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compat.h"
#include "tokenizer.h"

#define TABLE_SIZE (1 << 18)

/* Open-addressing string table mapping keys to integers. */
struct table {
    char **keys;
    int *vals;
};

struct clipcl_bpe {
    struct table vocab;     /* Symbol (UTF-8) -> token id. */
    struct table ranks;     /* "first second" -> merge rank. */
    char byte_char[256][3]; /* bytes_to_unicode as UTF-8 strings. */
    int sot, eot;           /* Start and end token ids. */
};

static uint32_t hash(const char *s)
{
    uint32_t h = 2166136261u;

    while (*s)
        h = (h ^ (unsigned char)*s++) * 16777619u;
    return h;
}

static void table_put(struct table *t, const char *key, int val)
{
    uint32_t i = hash(key) & (TABLE_SIZE - 1);

    while (t->keys[i]) {
        if (strcmp(t->keys[i], key) == 0) {
            t->vals[i] = val; /* The last one wins, as in dict(zip()). */
            return;
        }
        i = (i + 1) & (TABLE_SIZE - 1);
    }
    t->keys[i] = G_store(key);
    t->vals[i] = val;
}

static int table_get(const struct table *t, const char *key)
{
    uint32_t i = hash(key) & (TABLE_SIZE - 1);

    while (t->keys[i]) {
        if (strcmp(t->keys[i], key) == 0)
            return t->vals[i];
        i = (i + 1) & (TABLE_SIZE - 1);
    }
    return -1;
}

/* bytes_to_unicode(): printable bytes map to themselves as code points,
 * the others to 256 + n, in byte order (the reference's function). The
 * mapped code points stay below 0x800, so two UTF-8 bytes suffice. */
static void bytes_to_unicode(int cp[256])
{
    int b, n = 0;

    for (b = 0; b < 256; b++) {
        if ((b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) ||
            (b >= 0xAE && b <= 0xFF))
            cp[b] = b;
        else
            cp[b] = 256 + n++;
    }
}

static void utf8(int cp, char *out)
{
    if (cp < 0x80) {
        out[0] = (char)cp;
        out[1] = '\0';
    }
    else {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        out[2] = '\0';
    }
}

static int read_file(const char *path, char **buf, size_t *len, char *err,
                     size_t errsz)
{
    FILE *f = fopen(path, "rb");
    char *b;
    long n;

    if (!f) {
        snprintf(err, errsz, "tokenizer: cannot open <%s>", path);
        return -1;
    }
    if (fseek(f, 0, SEEK_END) != 0 || (n = ftell(f)) < 0 ||
        fseek(f, 0, SEEK_SET) != 0) {
        snprintf(err, errsz, "tokenizer: cannot size <%s>", path);
        fclose(f);
        return -1;
    }
    b = G_malloc((size_t)n + 1);
    if (fread(b, 1, (size_t)n, f) != (size_t)n) {
        snprintf(err, errsz, "tokenizer: cannot read <%s>", path);
        G_free(b);
        fclose(f);
        return -1;
    }
    b[n] = '\0';
    fclose(f);
    *buf = b;
    *len = (size_t)n;
    return 0;
}

static int hexval(char c)
{
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
    if (c >= 'A' && c <= 'F')
        return c - 'A' + 10;
    return -1;
}

/* A JSON string with the standard escapes; \uXXXX encodes a BMP code
 * point as UTF-8 (the vocabulary holds no surrogates). */
static int json_string(const char **pp, const char *end, char **out,
                       const char *path, char *err, size_t errsz)
{
    const char *p = *pp;
    char *s, *o;

    if (p >= end || *p != '"') {
        snprintf(err, errsz, "tokenizer: malformed <%s>: expected a string",
                 path);
        return -1;
    }
    p++;
    s = o = G_malloc((size_t)(end - p) + 1);
    while (p < end && *p != '"') {
        if (*p != '\\') {
            *o++ = *p++;
            continue;
        }
        p++;
        if (p >= end)
            break;
        if (*p == 'u') {
            unsigned cp = 0;
            int k;

            p++;
            for (k = 0; k < 4; k++) {
                int d = p < end ? hexval(*p) : -1;

                if (d < 0)
                    break;
                cp = (cp << 4) | (unsigned)d;
                p++;
            }
            if (k < 4 || (cp >= 0xD800 && cp <= 0xDFFF)) {
                snprintf(err, errsz,
                         "tokenizer: malformed <%s>: bad \\u escape", path);
                G_free(s);
                return -1;
            }
            if (cp < 0x80)
                *o++ = (char)cp;
            else if (cp < 0x800) {
                *o++ = (char)(0xC0 | (cp >> 6));
                *o++ = (char)(0x80 | (cp & 0x3F));
            }
            else {
                *o++ = (char)(0xE0 | (cp >> 12));
                *o++ = (char)(0x80 | ((cp >> 6) & 0x3F));
                *o++ = (char)(0x80 | (cp & 0x3F));
            }
            continue;
        }
        switch (*p) {
        case '"':
            *o++ = '"';
            break;
        case '\\':
            *o++ = '\\';
            break;
        case '/':
            *o++ = '/';
            break;
        case 'b':
            *o++ = '\b';
            break;
        case 'f':
            *o++ = '\f';
            break;
        case 'n':
            *o++ = '\n';
            break;
        case 'r':
            *o++ = '\r';
            break;
        case 't':
            *o++ = '\t';
            break;
        default:
            snprintf(err, errsz,
                     "tokenizer: malformed <%s>: unknown escape \\%c", path,
                     *p);
            G_free(s);
            return -1;
        }
        p++;
    }
    if (p >= end || *p != '"') {
        snprintf(err, errsz, "tokenizer: malformed <%s>: unterminated string",
                 path);
        G_free(s);
        return -1;
    }
    *o = '\0';
    p++;
    *pp = p;
    *out = s;
    return 0;
}

static void json_ws(const char **pp, const char *end)
{
    while (*pp < end &&
           (**pp == ' ' || **pp == '\n' || **pp == '\r' || **pp == '\t'))
        (*pp)++;
}

/* vocab.json: a flat { "symbol": id, ... } object. */
static int parse_vocab(struct clipcl_bpe *tk, const char *path, const char *buf,
                       size_t len, char *err, size_t errsz)
{
    const char *p = buf, *end = buf + len;

    json_ws(&p, end);
    if (p >= end || *p != '{') {
        snprintf(err, errsz, "tokenizer: malformed <%s>: not an object", path);
        return -1;
    }
    p++;
    for (;;) {
        char *key;
        long id;
        char *e;

        json_ws(&p, end);
        if (p < end && *p == '}') {
            p++;
            break;
        }
        if (json_string(&p, end, &key, path, err, errsz))
            return -1;
        json_ws(&p, end);
        if (p >= end || *p != ':') {
            snprintf(err, errsz, "tokenizer: malformed <%s>: expected ':'",
                     path);
            G_free(key);
            return -1;
        }
        p++;
        json_ws(&p, end);
        id = strtol(p, &e, 10);
        if (e == p || id < 0 || id > 0x7fffffffL) {
            snprintf(err, errsz, "tokenizer: malformed <%s>: bad id", path);
            G_free(key);
            return -1;
        }
        p = e;
        table_put(&tk->vocab, key, (int)id);
        G_free(key);
        json_ws(&p, end);
        if (p < end && *p == ',') {
            p++;
            continue;
        }
        if (p < end && *p == '}') {
            p++;
            break;
        }
        snprintf(err, errsz, "tokenizer: malformed <%s>: expected ',' or '}'",
                 path);
        return -1;
    }
    json_ws(&p, end);
    if (p != end) {
        snprintf(err, errsz, "tokenizer: malformed <%s>: trailing data", path);
        return -1;
    }
    tk->sot = table_get(&tk->vocab, "<|startoftext|>");
    tk->eot = table_get(&tk->vocab, "<|endoftext|>");
    if (tk->sot < 0 || tk->eot < 0) {
        snprintf(err, errsz, "tokenizer: <%s> has no start or end token", path);
        return -1;
    }
    return 0;
}

/* merges.txt: a header line, then "first second" merge lines, the rank
 * by position among the non-empty merge lines (the reference reads
 * lines[1:] and drops the empty ones). */
static int parse_merges(struct clipcl_bpe *tk, const char *path,
                        const char *buf, size_t len, char *err, size_t errsz)
{
    const char *p = buf, *end = buf + len;
    int rank = 0;

    while (p < end && *p != '\n')
        p++;
    if (p < end)
        p++;
    while (p < end) {
        const char *start = p;
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        size_t llen = nl ? (size_t)(nl - p) : (size_t)(end - p);
        char line[1024], *a, *b;

        p = nl ? nl + 1 : end;
        if (llen >= sizeof(line)) {
            snprintf(err, errsz, "tokenizer: <%s> merge line too long", path);
            return -1;
        }
        memcpy(line, start, llen);
        line[llen] = '\0';
        while (llen > 0 && line[llen - 1] == '\r')
            line[--llen] = '\0';
        if (llen == 0)
            continue;
        a = line;
        while (*a == ' ' || *a == '\t')
            a++;
        b = a;
        while (*b && *b != ' ' && *b != '\t')
            b++; /* end of the first symbol */
        if (!*b) {
            snprintf(err, errsz,
                     "tokenizer: <%s> merge without a second "
                     "symbol",
                     path);
            return -1;
        }
        *b++ = '\0';
        while (*b == ' ' || *b == '\t')
            b++; /* start of the second symbol */
        {
            char *d = b;

            while (*d && *d != ' ' && *d != '\t')
                d++; /* end of the second symbol */
            while (*d == ' ' || *d == '\t')
                d++;
            if (*d) {
                snprintf(err, errsz,
                         "tokenizer: <%s> merge with more than "
                         "two symbols",
                         path);
                return -1;
            }
        }
        {
            char key[2048];

            snprintf(key, sizeof(key), "%s %s", a, b);
            table_put(&tk->ranks, key, rank++);
        }
    }
    if (rank == 0) {
        snprintf(err, errsz, "tokenizer: <%s> has no merges", path);
        return -1;
    }
    return 0;
}

/* Byte-pair encode one pre-token (already mapped through
 * bytes_to_unicode), appending its ids; -1 with err on a symbol
 * missing from the vocabulary. The merge loop follows the reference:
 * the minimum-rank pair wins, every occurrence of it merges in one
 * pass, and the last symbol carries the </w> word-end marker. */
static int bpe(const struct clipcl_bpe *tk, const char *const *chars,
               int nchars, int *ids, int *nids, int max, char *err,
               size_t errsz)
{
    char **w = G_malloc((size_t)nchars * sizeof(char *));
    int n = nchars, i, j, rc = 0;

    for (i = 0; i < n; i++) {
        if (i == n - 1) {
            size_t need = strlen(chars[i]) + 5; /* "</w>" and the NUL */

            w[i] = G_malloc(need);
            snprintf(w[i], need, "%s</w>", chars[i]);
        }
        else
            w[i] = G_store(chars[i]);
    }
    for (;;) {
        int best = -1, rank = 0x7fffffff;

        for (i = 0; i + 1 < n; i++) {
            size_t la = strlen(w[i]), lb = strlen(w[i + 1]);
            char *key = G_malloc(la + lb + 2);
            int r;

            snprintf(key, la + lb + 2, "%s %s", w[i], w[i + 1]);
            r = table_get(&tk->ranks, key);
            G_free(key);
            if (r >= 0 && r < rank) {
                rank = r;
                best = i;
            }
        }
        if (best < 0)
            break;
        {
            char *first = G_store(w[best]), *second = G_store(w[best + 1]);
            int m = 0;

            for (i = 0; i < n;) {
                if (i + 1 < n && strcmp(w[i], first) == 0 &&
                    strcmp(w[i + 1], second) == 0) {
                    size_t fl = strlen(first), sl = strlen(second);
                    char *dup = G_malloc(fl + sl + 1);

                    memcpy(dup, first, fl);
                    memcpy(dup + fl, second, sl + 1);
                    G_free(w[i]);
                    G_free(w[i + 1]);
                    w[m++] = dup;
                    i += 2;
                }
                else
                    w[m++] = w[i++];
            }
            n = m;
            G_free(first);
            G_free(second);
        }
        if (n == 1)
            break;
    }
    for (j = 0; j < n; j++) {
        int v = table_get(&tk->vocab, w[j]);

        if (v < 0) {
            snprintf(err, errsz,
                     "tokenizer: token <%s> missing from the vocabulary", w[j]);
            rc = -1;
        }
        else if (*nids < max)
            ids[(*nids)++] = v;
        G_free(w[j]);
    }
    G_free(w);
    return rc;
}

int clipcl_bpe_encode(const struct clipcl_bpe *tk, const char *text, int *ids,
                      int max, char *err, size_t errsz)
{
    static const char *contractions[] = {"'s", "'t",  "'re", "'ve",
                                         "'m", "'ll", "'d"};
    size_t len = strlen(text), j = 0;
    char *s;
    const char **chars;
    int n = 0, i, k, rc = 0;

    if (!tk || !text || !ids) {
        snprintf(err, errsz, "tokenizer: null argument");
        return -1;
    }
    /* lower().strip(): ASCII lower-casing, ASCII whitespace stripped
     * from both ends (tokenizer.h documents the approximation). */
    s = G_malloc(len + 1);
    for (i = 0; text[i]; i++)
        s[j++] = (char)tolower((unsigned char)text[i]);
    s[j] = '\0';
    while (j > 0 && isspace((unsigned char)s[j - 1]))
        j--;
    s[j] = '\0';

    chars = G_malloc((len + 1) * sizeof(char *));
    for (i = 0; s[i];) {
        unsigned char c = (unsigned char)s[i];
        int start = i, end = i, matched = 0;

        if (isspace(c)) {
            i++;
            continue;
        }
        /* The pre-tokenizing pattern, in the reference's order: the
         * two special tokens (answered without a BPE pass, as the
         * reference's cache does), the contractions, letter runs,
         * single digits, runs of other non-space characters. */
        if (strncmp(s + i, "<|startoftext|>", 15) == 0) {
            if (n < max)
                ids[n++] = tk->sot;
            i += 15;
            continue;
        }
        if (strncmp(s + i, "<|endoftext|>", 14) == 0) {
            if (n < max)
                ids[n++] = tk->eot;
            i += 14;
            continue;
        }
        for (k = 0; k < 7; k++) {
            size_t cl = strlen(contractions[k]);

            if (strncmp(s + i, contractions[k], cl) == 0) {
                end = i + (int)cl;
                matched = 1;
                break;
            }
        }
        if (!matched && (isalpha(c) || c >= 0x80)) {
            for (end = i; s[end] && (isalpha((unsigned char)s[end]) ||
                                     (unsigned char)s[end] >= 0x80);
                 end++)
                ;
            matched = 1;
        }
        if (!matched && isdigit(c)) {
            end = i + 1; /* [\p{N}] matches a single digit character */
            matched = 1;
        }
        if (!matched)
            for (end = i; s[end] && !isspace((unsigned char)s[end]) &&
                          !isalpha((unsigned char)s[end]) &&
                          (unsigned char)s[end] < 0x80 &&
                          !isdigit((unsigned char)s[end]);
                 end++)
                ;
        for (k = start; k < end; k++)
            chars[k - start] = tk->byte_char[(unsigned char)s[k]];
        if (bpe(tk, chars, end - start, ids, &n, max, err, errsz)) {
            rc = -1;
            break;
        }
        i = end;
    }
    G_free(s);
    G_free(chars);
    return rc ? -1 : n;
}

int clipcl_bpe_tokenize(const struct clipcl_bpe *tk, const char *text, int *ids,
                        char *err, size_t errsz)
{
    size_t len = strlen(text);
    int *enc, n, m, k;

    if (!tk || !text || !ids) {
        snprintf(err, errsz, "tokenizer: null argument");
        return -1;
    }
    /* Encode in full (a byte is at worst one id), then the CLIP
     * sequence: start, the first CONTEXT - 2 tokens, end, padding. */
    enc = G_malloc((len + 2) * sizeof(int));
    n = clipcl_bpe_encode(tk, text, enc, (int)(len + 1), err, errsz);
    if (n < 0) {
        G_free(enc);
        return -1;
    }
    m = n < CLIPCL_BPE_CONTEXT - 2 ? n : CLIPCL_BPE_CONTEXT - 2;
    ids[0] = tk->sot;
    memcpy(ids + 1, enc, (size_t)m * sizeof(int));
    ids[1 + m] = tk->eot;
    for (k = 2 + m; k < CLIPCL_BPE_CONTEXT; k++)
        ids[k] = tk->eot;
    G_free(enc);
    return CLIPCL_BPE_CONTEXT;
}

struct clipcl_bpe *clipcl_bpe_load(const char *vocab_path,
                                   const char *merges_path, char *err,
                                   size_t errsz)
{
    struct clipcl_bpe *tk;
    char *vbuf = NULL, *mbuf = NULL;
    size_t vlen = 0, mlen = 0;
    int cp[256], b;

    if (!vocab_path || !merges_path) {
        snprintf(err, errsz, "tokenizer: null path");
        return NULL;
    }
    tk = G_calloc(1, sizeof(*tk));
    tk->vocab.keys = G_calloc(TABLE_SIZE, sizeof(char *));
    tk->vocab.vals = G_calloc(TABLE_SIZE, sizeof(int));
    tk->ranks.keys = G_calloc(TABLE_SIZE, sizeof(char *));
    tk->ranks.vals = G_calloc(TABLE_SIZE, sizeof(int));
    bytes_to_unicode(cp);
    for (b = 0; b < 256; b++)
        utf8(cp[b], tk->byte_char[b]);

    if (read_file(vocab_path, &vbuf, &vlen, err, errsz))
        goto fail;
    if (parse_vocab(tk, vocab_path, vbuf, vlen, err, errsz))
        goto fail;
    G_free(vbuf);
    vbuf = NULL;
    if (read_file(merges_path, &mbuf, &mlen, err, errsz))
        goto fail;
    if (parse_merges(tk, merges_path, mbuf, mlen, err, errsz))
        goto fail;
    return tk;

fail:
    G_free(vbuf);
    G_free(mbuf);
    clipcl_bpe_free(tk);
    return NULL;
}

void clipcl_bpe_free(struct clipcl_bpe *tk)
{
    int i;

    if (!tk)
        return;
    for (i = 0; i < TABLE_SIZE; i++) {
        G_free(tk->vocab.keys[i]);
        G_free(tk->ranks.keys[i]);
    }
    G_free(tk->vocab.keys);
    G_free(tk->vocab.vals);
    G_free(tk->ranks.keys);
    G_free(tk->ranks.vals);
    G_free(tk);
}