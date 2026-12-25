"""Tests of the clipcl Python module.

MODULE:     clipcl_test
AUTHOR(S):  Yann Chemin
PURPOSE:    Load libclipcl through the Python module and check the
            version, the device, the error paths, and — when the pinned
            weights are present — the CLIP text and image embeddings,
            the zero-shot ranking, the GeoCLIP top-5 geolocation and the
            StreetCLIP ranking against the C goldens (tests/ref/golden).

SPDX-License-Identifier: Unlicense

Environment:
    CLIPCL_LIBRARY     libclipcl to test (default: the installed one)
    CLIPCL_MODELS      models root (default: $HOME/models)
    CLIPCL_TEST_KAUAI  the Kauai photo; the image checks skip without it
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import clipcl

REPO = Path(__file__).resolve().parents[2]
GOLDEN = REPO / "tests" / "ref" / "golden"

# The Kauai top-5 of the goldens (tests/ref/make_reference.py): the same
# exact values tests/test_api.c compares against (float32 results
# widened to double).
KAUAI_TOP5 = [
    (22.197973251342773, -159.6219024658203, 0.07313380390405655),
    (22.178503036499023, -159.65005493164062, 0.07040779292583466),
    (22.175880432128906, -159.6542205810547, 0.0679362490773201),
    (22.175119400024414, -159.65589904785156, 0.06688261032104492),
    (22.150224685668945, -159.66355895996094, 0.05267700180411339),
]
PROMPTS = [
    "a photo of a street",
    "a photo of a beach",
    "a photo of a mountain",
    "Paris, France",
    "New York City, United States",
]
NAGASAKI_LABELS = [
    "China",
    "South Korea",
    "Japan",
    "Phillipines",
    "Taiwan",
    "Vietnam",
    "Cambodia",
]


def _cosine(a, b) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def _weights(kind: str) -> bool:
    return clipcl.models_present(kind)[1] == 0


def _kauai() -> np.ndarray | None:
    """The Kauai photo as HWC uint8, or None (and the check skips)."""
    path = os.environ.get("CLIPCL_TEST_KAUAI") or str(
        Path.home() / "dev/geo-clip/geoclip/images/Kauai.png"
    )
    if not Path(path).is_file():
        return None
    try:
        from PIL import Image
    except ImportError:  # e.g. the autopkgtest testbed: no Pillow
        return None
    return np.asarray(Image.open(path).convert("RGB"))


def _nagasaki() -> np.ndarray | None:
    path = Path(clipcl.default_models_dir()) / "streetclip" / "nagasaki.jpg"
    if not path.is_file():
        return None
    try:
        from PIL import Image
    except ImportError:  # e.g. the autopkgtest testbed: no Pillow
        return None
    return np.asarray(Image.open(path).convert("RGB"))


# --------------------------------------------------------------------------
# The library itself.


def test_version_and_abi():
    assert clipcl.version().count(".") == 2
    assert clipcl.abi_version() == clipcl._lib.ABI_VERSION


def test_list_devices():
    text = clipcl.list_devices()
    assert "platform 0:" in text


def test_default_models_dir():
    assert Path(clipcl.default_models_dir()).is_absolute()


@pytest.mark.parametrize("kind", clipcl.KINDS)
def test_model_dir_and_present(kind):
    assert Path(clipcl.model_dir(kind)).is_absolute()
    present, missing = clipcl.models_present(kind)
    assert present >= 0 and missing >= 0


def test_bad_arguments():
    with pytest.raises(ValueError):
        clipcl.Model(None, "nope")
    with pytest.raises(ValueError):
        clipcl.models_present("nope")
    with pytest.raises(ValueError):
        clipcl.model_dir("nope")
    with pytest.raises(ValueError):
        clipcl.Context(profile="quantum")
    with pytest.raises(ValueError):
        clipcl.Context(precision="int4")


def test_context_and_errors():
    with clipcl.Context() as ctx:
        assert ctx.device_name
        assert ctx.profile in clipcl.PROFILES
        assert ctx.profile_reason
        with pytest.raises(clipcl.Error):
            clipcl.Model(ctx, "clip", dir="/nonexistent/clipcl")


# --------------------------------------------------------------------------
# CLIP against the goldens.


def test_clip_text_embeddings():
    if not _weights("clip"):
        pytest.skip("clip weights missing")
    ref = np.load(GOLDEN / "text_embeddings.npy")
    with clipcl.Context() as ctx, clipcl.Model(ctx, "clip") as m:
        out = m.text_embed(PROMPTS)
        assert out.shape == (5, 768)
        for i in range(5):
            assert _cosine(out[i], ref[i]) >= 0.9999, f"prompt {i}"


def test_clip_image_and_rank():
    img = _kauai()
    if img is None:
        pytest.skip("no Kauai photo (CLIPCL_TEST_KAUAI)")
    if not _weights("clip"):
        pytest.skip("clip weights missing")
    ref = np.load(GOLDEN / "kauai_image_embedding.npy")[0]
    with clipcl.Context() as ctx, clipcl.Model(ctx, "clip") as m:
        emb = m.image_embed(img)
        assert emb.shape == (768,)
        assert _cosine(emb, ref) >= 0.9999
        # A 4-channel array and a padded-stride view give the same
        # embedding (the library drops the alpha and copies padded rows).
        rgba = np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])
        assert _cosine(m.image_embed(rgba), ref) >= 0.999999
        h, w = img.shape[:2]
        padded = np.zeros((h, w * 3 + 16), np.uint8)
        padded[:, : w * 3] = img.reshape(h, -1)
        view = padded[:, : w * 3].reshape(h, w, 3)  # rows padded by 16
        assert not view.flags["C_CONTIGUOUS"]
        assert _cosine(m.image_embed(view), ref) >= 0.999999
        # The ranking of the golden prompts: same order as the golden
        # logits (ties in ascending label index), probabilities within
        # 1e-4 of the golden's, followed in rank order.
        logits = np.load(GOLDEN / "kauai_text_logits.npy")[0]
        gprobs = np.load(GOLDEN / "kauai_text_probs.npy")[0]
        want = np.argsort(-logits, kind="stable")
        got = m.rank(img, PROMPTS)
        assert [PROMPTS[i] for i in want] == [l for l, _ in got]
        for j, (_, p) in enumerate(got):
            assert abs(p - gprobs[want[j]]) <= 1e-4, f"prob {j}"


def test_concurrent_calls_match_sequential():
    """Threads sharing one model get the answers of calls made alone:
    ctypes releases the GIL, so the library itself must serialise them."""
    if not _weights("clip"):
        pytest.skip("clip weights missing")
    rng = np.random.default_rng(0)
    y, x = np.mgrid[:256, :256]
    photos = [
        np.dstack([128 + y // 2, y * 0 + 20, y * 0 + 20]).astype(np.uint8),
        np.dstack([((x // 32 + y // 32) % 2) * 255] * 3).astype(np.uint8),
        rng.integers(0, 256, (256, 256, 3), np.uint8),
    ]
    labels = ["a red wall", "a chessboard", "noise"]
    with clipcl.Context() as ctx, clipcl.Model(ctx, "clip") as m:
        alone = [dict(m.rank(img, labels)) for img in photos]
        assert [max(r, key=r.get) for r in alone] == labels
        with ThreadPoolExecutor(len(photos)) as pool:
            for _ in range(4):
                for got, ref in zip(pool.map(lambda i: m.rank(i, labels), photos), alone):
                    assert dict(got) == pytest.approx(ref, abs=1e-4)


# --------------------------------------------------------------------------
# GeoCLIP against the goldens.


def test_geolocate_top5():
    img = _kauai()
    if img is None:
        pytest.skip("no Kauai photo (CLIPCL_TEST_KAUAI)")
    if not _weights("geoclip"):
        pytest.skip("geoclip weights missing")
    with clipcl.Context() as ctx, clipcl.Model(ctx, "geoclip") as m:
        m.gallery()
        top = m.geolocate(img, top_k=5)
        assert len(top) == 5
        for j, (lat, lon, p) in enumerate(top):
            rlat, rlon, rp = KAUAI_TOP5[j]
            assert abs(lat - rlat) <= 1e-6, f"top{j} lat"
            assert abs(lon - rlon) <= 1e-6, f"top{j} lon"
            assert abs(p - rp) <= 1e-3, f"top{j} prob"
        with pytest.raises(clipcl.Error):
            m.text_embed(["x"])  # GeoCLIP has no text side


# --------------------------------------------------------------------------
# StreetCLIP (optional, CC-BY-NC-4.0).


def test_streetclip_rank():
    img = _nagasaki()
    if img is None:
        pytest.skip("no streetclip nagasaki photo")
    if not _weights("streetclip"):
        pytest.skip("streetclip weights missing")
    ref_idx = np.load(GOLDEN / "streetclip_nagasaki_rank_idx.npy")[0]
    ref_prob = np.load(GOLDEN / "streetclip_nagasaki_rank_prob.npy")[0]
    with clipcl.Context() as ctx, clipcl.Model(ctx, "streetclip") as m:
        got = m.rank(img, NAGASAKI_LABELS)
        order = [NAGASAKI_LABELS.index(l) for l, _ in got]
        assert order == list(ref_idx), "rank order"
        for j, (_, p) in enumerate(got):
            assert abs(p - ref_prob[j]) <= 1e-3, f"prob {j}"
        emb = m.image_embed(img)
        ref = np.load(GOLDEN / "streetclip_nagasaki_image_embedding.npy")[0]
        assert _cosine(emb, ref) >= 0.9999


# --------------------------------------------------------------------------
# Fetch: offline, against the default root.


def test_fetch_offline():
    if _weights("clip") and _weights("geoclip"):
        clipcl.fetch("clip", offline=True)  # everything present: no error
    else:
        with pytest.raises(clipcl.Error):
            clipcl.fetch("clip", offline=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))