#!/usr/bin/env python3
"""Synthetic P5 references for clip_opencl.

The golden text dumps cover the five reference prompts; these pin the
paths they miss, with tests/ref/make_reference.py's own classes and
tokenizer (imported, not reimplemented):

  text_block_{i}.npy  (77, 768) float32: the output of text block i
                      (after both residuals) for TEXT_PROMPTS[0], the
                      block-by-block check of the causal tower;
  text_ids_cases.npy  (ncases, 77) int64: clipcl_bpe_tokenize of each
                      CASES string, pinning the truncation at CONTEXT -
                      2 tokens, the contraction and punctuation pre-
                      tokenization, single-digit tokens and pre-
                      composed non-ASCII letters (the tokenizer's
                      documented fidelity region, src/tokenizer.h).

Regenerate with:
  /tmp/opencode/clipcl-venv/bin/python tests/ref/make_text_synth.py
"""
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "ref"))
import make_reference as mr  # noqa: E402  (classes and tokenizer only)

OUT = ROOT / "tests" / "ref" / "synth"

CASES = [
    # Longer than the CONTEXT - 2 = 75 token budget: truncated.
    "a photo of a street with many cars and people walking along the "
    "sidewalk near the beach at sunset with mountains in the background "
    "and birds flying over the ocean waves on a clear sunny day in the "
    "city of lights and shadows where the water meets the sand and the "
    "sky turns gold and red while the clouds drift slowly over the "
    "horizon and the wind carries the sound of the waves to the shore "
    "where children play and families gather to watch the sun go down "
    "behind the distant hills and valleys filled with trees and flowers "
    "of every color under the warm evening light of a long summer day",
    # Contractions ('t, 'll) and a stranded apostrophe.
    "don't stop believin', we'll keep it going",
    # Digits are single pre-tokens, punctuation runs between them.
    "room 42, gate 7, exit 13!",
    # Pre-composed non-ASCII letters (lower case: the fidelity
    # region of the port).
    "café 日本語",
    # ASCII punctuation around a spaced em dash.
    "Paris, France — a beautiful city!",
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sd = mr.load_safetensors(mr.CLIP_DIR / "model.safetensors")
    tok = mr.SimpleCLIPTokenizer(mr.CLIP_DIR / "vocab.json",
                                 mr.CLIP_DIR / "merges.txt")
    text = mr.CLIPText(sd).eval()

    # Block outputs for the first golden prompt.
    ids = tok.tokenize([mr.TEXT_PROMPTS[0]], 77)
    with torch.no_grad():
        pos = torch.arange(77).unsqueeze(0)
        x = text.token_embedding(ids) + text.position_embedding(pos)
        for i, b in enumerate(text.blocks):
            x = b(x)
            np.save(OUT / f"text_block_{i}.npy", x[0].numpy())
    print("wrote 12 text_block_*.npy", tuple(x.shape))

    # Tokenizer cases.
    rows = []
    for s in CASES:
        n = len(tok.encode(s))
        rows.append(tok.tokenize([s], 77)[0].numpy())
        print(f"  case: {n} raw tokens -> {'truncated' if n > 75 else 'kept'}")
    np.save(OUT / "text_ids_cases.npy", np.array(rows, dtype=np.int64))
    print("wrote text_ids_cases.npy", len(CASES), "cases")


if __name__ == "__main__":
    main()