/* SPDX-License-Identifier: Unlicense
 * tokenizer.h — the CLIP byte-pair encoding tokenizer (P5).
 *
 * A port of tests/ref/make_reference.py:SimpleCLIPTokenizer, the
 * tokenizer the P0 golden ids were produced with: vocab.json (symbol ->
 * id) and merges.txt (merge rank), byte-level encoding, the CLIP
 * pre-tokenizing pattern, lower-casing and stripping, start and end
 * tokens, padding with the end token to the context of 77.
 *
 * Fidelity notes (TODO section 7, item 3): ASCII text is tokenized
 * exactly like the reference. For non-ASCII text, bytes >= 0x80 are
 * letter-class (the reference's \p{L}); there is no Unicode case
 * folding beyond ASCII and no ftfy-style cleaning, so decomposed
 * sequences and non-ASCII upper case may differ from the reference.
 */
#ifndef CLIPCL_TOKENIZER_H
#define CLIPCL_TOKENIZER_H

#include <stddef.h>

/* Fixed by the vocabulary (TODO section 2.3): 49408 tokens, context
 * 77, start token 49406, end token 49407 (the pad token). */
#define CLIPCL_BPE_VOCAB 49408
#define CLIPCL_BPE_CONTEXT 77

/* A loaded tokenizer. The struct is opaque. */
struct clipcl_bpe;

/* Load vocab.json (a flat JSON object, symbol -> id) and merges.txt (a
 * header line then "first second" merge lines, rank by position).
 *
 * Returns the tokenizer, or NULL with err set when a file cannot be
 * read, is malformed, or has no start/end token. */
struct clipcl_bpe *clipcl_bpe_load(const char *vocab_path,
                                   const char *merges_path, char *err,
                                   size_t errsz);

void clipcl_bpe_free(struct clipcl_bpe *tk);

/* Encode text: lower-case, strip, pre-tokenize, byte-map, BPE, vocab
 * lookup; no special tokens, no padding, no truncation. At most max ids
 * are written. Returns the number written, or -1 with err set on a
 * malformed symbol or a token missing from the vocabulary. */
int clipcl_bpe_encode(const struct clipcl_bpe *tk, const char *text, int *ids,
                      int max, char *err, size_t errsz);

/* The CLIP sequence: the start token, at most CLIPCL_BPE_CONTEXT - 2
 * encoded tokens, the end token, then the end token again until the
 * sequence holds CLIPCL_BPE_CONTEXT ids. Returns CLIPCL_BPE_CONTEXT,
 * or -1 with err set as clipcl_bpe_encode. */
int clipcl_bpe_tokenize(const struct clipcl_bpe *tk, const char *text, int *ids,
                        char *err, size_t errsz);

#endif /* CLIPCL_TOKENIZER_H */