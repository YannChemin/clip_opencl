#!/usr/bin/env python3
"""Synthetic P3 references for clip_opencl.

The four golden photos only exercise downscaling; these deterministic
patterns cover the paths they miss: upscaling (filter support unscaled,
ksize 5), RGBA alpha drop, identity resize with and without centre crop,
and odd scale ratios. Inputs are saved as {name}_rgb.npy (HWC uint8,
3 or 4 channels), PIL-preprocessed outputs as {name}_pre.npy (CHW
float32, 3x224x224), both under tests/ref/synth/.

The pattern is a closed form so the dumps are reproducible:
    u8(x, y, c) = (x * 73 + y * 151 + c * 211 + (x * y) % 253) % 256

Regenerate with:
  /tmp/opencode/clipcl-venv/bin/python tests/ref/make_synth.py
"""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tests" / "ref" / "synth"

# name, width, height, channels
CASES = [
    ("up_rgba", 100, 64, 4),     # upscale both axes, alpha dropped
    ("tall", 200, 500, 3),       # upscale, crop top/bottom of 560 rows
    ("wide_id_crop", 448, 224, 3),  # no resample at all, crop left/right
    ("identity", 224, 224, 3),   # no resample, no crop
    ("odd_333x222", 333, 222, 3),   # slight upscale, crop left/right
    ("down_512x384", 512, 384, 3),  # downscale 512->298, 384->224
]

SIZE = 224
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def pattern(w, h, c):
    x = np.arange(w)[None, :, None]
    y = np.arange(h)[:, None, None]
    ch = np.arange(c)[None, None, :]
    return ((x * 73 + y * 151 + ch * 211 + (x * y) % 253) % 256).astype(np.uint8)


def pil_preprocess(image, size=SIZE):
    # Same as tests/ref/make_reference.py:pil_preprocess.
    w, h = image.size
    if w < h:
        new_w = size
        new_h = int(h * size / w)
    else:
        new_h = size
        new_w = int(w * size / h)
    img = image.resize((new_w, new_h), resample=Image.BICUBIC)
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    img = img.crop((left, top, left + size, top + size))
    arr = np.array(img).astype(np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return np.transpose(arr, (2, 0, 1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, w, h, c in CASES:
        arr = pattern(w, h, c)
        np.save(OUT / f"{name}_rgb.npy", arr)
        mode = "RGBA" if c == 4 else "RGB"
        img = Image.fromarray(arr, mode).convert("RGB")
        pre = pil_preprocess(img)
        np.save(OUT / f"{name}_pre.npy", pre)
        print(f"{name}: {w}x{h} {mode} -> {pre.shape} {pre.dtype}")


if __name__ == "__main__":
    main()
