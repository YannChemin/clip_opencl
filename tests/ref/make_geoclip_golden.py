#!/usr/bin/env python3
"""Derive the GeoCLIP top-5 goldens from tests/ref/golden/meta.json.

The P0 reference records, for each of the four golden photos, the top-5
gallery indices, their softmax probabilities and their (lat, lon) in
meta.json. Parsing JSON in the C test is fragile, so this converts the
two arrays the test compares against into .npy (the (lat, lon) follow
from the indices and the gallery CSV, so they are not duplicated):

  geoclip_top5_idx.npy   (nimages, 5) int64
  geoclip_top5_prob.npy  (nimages, 5) float32

in the order of meta.json's "images". Regenerate with:
  /tmp/opencode/clipcl-venv/bin/python tests/ref/make_geoclip_golden.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests" / "ref" / "golden"
SYNTH = ROOT / "tests" / "ref" / "synth"


def main():
    SYNTH.mkdir(parents=True, exist_ok=True)
    meta = json.loads((GOLDEN / "meta.json").read_text())
    images = meta["images"]
    idx = np.array([meta["geoclip_top5"][im]["top5_idx"] for im in images],
                   dtype=np.int64)
    prob = np.array([meta["geoclip_top5"][im]["top5_prob"] for im in images],
                    dtype=np.float32)
    np.save(SYNTH / "geoclip_top5_idx.npy", idx)
    np.save(SYNTH / "geoclip_top5_prob.npy", prob)
    print("wrote geoclip_top5_idx.npy", idx.shape,
          "geoclip_top5_prob.npy", prob.shape)
    for im, i, p in zip(images, idx, prob):
        print(f"  {im}: {list(i)} {np.round(p, 4).tolist()}")


if __name__ == "__main__":
    main()