# clipcl (Python)

Python module for libclipcl: CLIP ViT-L/14, GeoCLIP and StreetCLIP on any
OpenCL device, without PyTorch and without transformers. It loads
`libclipcl.so.0` (package `libclipcl0`) through ctypes and reads the
pinned weights from `$CLIPCL_MODELS` or `$HOME/models` (fetch them once
with `clipcl.fetch(kind)` or the `clipcl` command).

```python
import numpy as np
from PIL import Image  # or GDAL, or any decoder to HWC uint8
import clipcl

img = np.asarray(Image.open("Kauai.png").convert("RGB"))

with clipcl.Context(profile="auto", precision="fp16") as ctx:
    geo = clipcl.Model(ctx, "geoclip")
    for lat, lon, p in geo.geolocate(img, top_k=5):
        print(f"{lat:10.5f} {lon:11.5f} {p:.4f}")

    clip = clipcl.Model(ctx, "clip")
    emb = clip.image_embed(img)            # (768,) float32, L2-normalised
    texts = clip.text_embed(["a beach"])   # (1, 768) float32
    for label, p in clip.rank(img, ["beach", "city"]):
        print(label, p)
```

Images are HWC uint8 numpy arrays with 3 (RGB) or 4 (RGBA, the alpha
dropped) channels; non-contiguous arrays with a padded row stride go
through without a copy. Texts take
the CLIP BPE tokenizer (lower-case cleaning, at most 75 tokens).
GeoCLIP has no text side (`Error` on `text_embed` and `rank`).

StreetCLIP (`clipcl.Model(ctx, "streetclip")`) is CC-BY-NC-4.0: optional,
never required, never redistributed; it is only fetched when named.

Environment: `CLIPCL_LIBRARY` (library path), `CLIPCL_DEVICE`,
`CLIPCL_MODELS`, `CLIPCL_PROFILE`, `CLIPCL_OFFLINE`.
