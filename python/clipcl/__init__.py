"""Python module for libclipcl: CLIP, GeoCLIP and StreetCLIP on OpenCL.

MODULE:     clipcl
AUTHOR(S):  Yann Chemin
PURPOSE:    Call libclipcl (package libclipcl0) from Python through ctypes:
            open an OpenCL device, load CLIP ViT-L/14, GeoCLIP or
            StreetCLIP from the pinned weights, embed photos (numpy arrays)
            and texts, rank zero-shot labels and geolocate photos against
            the 100 000-point GPS gallery, all as Python objects and numpy
            arrays. No PyTorch, no transformers. Image decoding is the
            caller's job (the library takes plain arrays); see the tests
            for a GDAL reader.

SPDX-License-Identifier: Unlicense

Example::

    import numpy as np
    import clipcl

    with clipcl.Context(profile="auto", precision="fp16") as ctx:
        geo = clipcl.Model(ctx, "geoclip")
        img = read_rgb("Kauai.png")  # HWC uint8, 3 or 4 channels
        for lat, lon, p in geo.geolocate(img, top_k=5):
            print(f"{lat:.5f} {lon:.5f} {p:.4f}")

Threads: a Context and its Models may be used from several threads at once
(libclipcl 0.1.1 or later). Calls on one Context, whatever the Model, run one
after the other; separate Contexts run in parallel. Close a Model only
when no other thread is using it.
"""

from __future__ import annotations

import ctypes
import os
from ctypes import byref, c_char_p, c_float, c_int, c_size_t, c_void_p

import numpy as np

from . import _lib
from ._lib import lib

__all__ = [
    "Context",
    "Error",
    "Model",
    "abi_version",
    "default_models_dir",
    "fetch",
    "list_devices",
    "model_dir",
    "models_present",
    "version",
]

KINDS = ("clip", "streetclip", "geoclip")
PROFILES = ("auto", "cpu", "igpu", "dgpu", "egpu")
PRECISIONS = ("fp32", "fp16")
_ERRLEN = 1024


class Error(RuntimeError):
    """A libclipcl call failed; the message is the library's.

    When the device or the memory failed, it says to relaunch the analysis:
    no result was produced, and the same call can be made again."""


def version() -> str:
    """Version of the loaded libclipcl."""
    return lib.clipcl_version().decode()


def abi_version() -> int:
    """Binary interface version of the loaded libclipcl."""
    return lib.clipcl_abi_version()


if abi_version() != _lib.ABI_VERSION:
    raise ImportError(
        f"libclipcl ABI {abi_version()} does not match this module "
        f"(ABI {_lib.ABI_VERSION}): install matching libclipcl0 and "
        "python3-clipcl packages"
    )


def _err() -> ctypes.Array:
    return ctypes.create_string_buffer(_ERRLEN)


def _fail(what: str, err: ctypes.Array) -> Error:
    return Error(f"{what}: {err.value.decode(errors='replace') or 'unknown error'}")


def _memstream(write) -> str:
    """Run write(FILE *) into an in-memory stream and return the text."""
    buf, size = c_void_p(), c_size_t()
    f = _lib.libc.open_memstream(byref(buf), byref(size))
    if not f:
        raise Error("open_memstream failed")
    try:
        rc = write(f)
    finally:
        _lib.libc.fclose(f)
    try:
        text = ctypes.string_at(buf, size.value).decode() if buf.value else ""
    finally:
        _lib.libc.free(buf)
    if rc != 0:
        raise Error(text.strip() or "write failed")
    return text


def list_devices() -> str:
    """The OpenCL platforms and devices with their profile, as
    `clipcl info` prints them."""
    return _memstream(lambda f: 0 if lib.clipcl_list_devices(f) >= 0 else -1)


def default_models_dir() -> str:
    """The central weights folder ($CLIPCL_MODELS or $HOME/models)."""
    buf = ctypes.create_string_buffer(4096)
    if lib.clipcl_default_models_dir(buf, len(buf)):
        raise Error("cannot determine the models folder")
    return buf.value.decode()


def model_dir(kind: str) -> str:
    """The folder holding one model's files (see the clipcl man page)."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    buf = ctypes.create_string_buffer(4096)
    rc = lib.clipcl_model_dir(KINDS.index(kind), None, buf, len(buf))
    if rc:
        raise Error(f"cannot determine the {kind} folder")
    return buf.value.decode()


def models_present(kind: str) -> tuple[int, int]:
    """How many of the files clipcl.Model needs for kind are present,
    and how many are missing."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    np_, nm = c_int(), c_int()
    rc = lib.clipcl_models_present(KINDS.index(kind), None, byref(np_), byref(nm))
    if rc:
        raise Error(f"cannot check the {kind} weights")
    return np_.value, nm.value


def fetch(
    kind: str,
    root: str | None = None,
    offline: bool = False,
    yes: bool = False,
    progress=None,
) -> None:
    """Download the missing files of kind, SHA-256 verified.

    :param kind: "clip", "streetclip" or "geoclip"
    :param root: models folder; None the default one
    :param offline: never touch the network; the missing files raise
    :param yes: download everything missing, asking nothing
    :param progress: callable(fraction, path) per file
    :raises Error: on a failed, declined or missing download
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    o = _lib.FetchOptions()
    o.offline, o.yes = int(offline), int(yes)
    prog = (
        _lib.FETCH_PROGRESS_FN(
            lambda _u, frac, path: progress(frac, (path or b"").decode())
        )
        if progress
        else None
    )
    if prog:
        o.progress = prog
    err = _err()
    rc = lib.clipcl_models_fetch(
        None, KINDS.index(kind), os.fsencode(root) if root else None, byref(o), err, _ERRLEN
    )
    if rc:
        raise _fail(f"fetching {kind}", err)


class Context:
    """An OpenCL device, shared by models.

    :param device: substring of the platform or device name, or "P:D";
        None uses $CLIPCL_DEVICE, else the first GPU that builds the
        kernels, else the first device that does
    :param profile: "auto", "cpu", "igpu", "dgpu" or "egpu"
    :param precision: "fp32", or "fp16" weight storage (needs cl_khr_fp16)
    :param verbose: 0 silent, 1 messages, 2 details, 3 debugging and timing
    :param progress: callable(fraction, stage) for model loads and runs
    :param log: callable(level, message); replaces printing on stderr
    """

    def __init__(
        self,
        device: str | None = None,
        profile: str = "auto",
        precision: str = "fp32",
        verbose: int = 0,
        progress=None,
        log=None,
    ):
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {', '.join(PROFILES)}")
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}")
        o = _lib.CtxOptions()
        lib.clipcl_ctx_options_default(byref(o))
        self._device = device.encode() if device else None
        o.device = self._device
        o.profile, o.precision, o.verbose = (
            PROFILES.index(profile),
            PRECISIONS.index(precision),
            verbose,
        )
        # The C callbacks must live as long as the context.
        self._progress = (
            _lib.PROGRESS_FN(
                lambda _u, frac, stage: progress(frac, (stage or b"").decode())
            )
            if progress
            else None
        )
        self._log = (
            _lib.LOG_FN(
                lambda _u, level, msg: log(level, (msg or b"").decode(errors="replace"))
            )
            if log
            else None
        )
        if self._progress:
            o.progress = self._progress
        if self._log:
            o.log = self._log
        err = _err()
        self._p = lib.clipcl_ctx_create(byref(o), err, _ERRLEN)
        if not self._p:
            raise _fail("cannot open the OpenCL device", err)

    @property
    def device_name(self) -> str:
        return lib.clipcl_ctx_device_name(self._p).decode()

    @property
    def platform_name(self) -> str:
        return lib.clipcl_ctx_platform_name(self._p).decode()

    @property
    def profile(self) -> str:
        """The profile in use (the detected one when "auto" was asked)."""
        return lib.clipcl_profile_name(lib.clipcl_ctx_profile(self._p)).decode()

    @property
    def profile_reason(self) -> str:
        return lib.clipcl_ctx_profile_reason(self._p).decode()

    def close(self) -> None:
        """Close the context; the device is released with its last model."""
        if getattr(self, "_p", None):
            lib.clipcl_ctx_destroy(self._p)
            self._p = None

    def __enter__(self) -> Context:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def _image(img) -> tuple:
    """(pointer, width, height, channels, stride) of a HWC uint8 array.

    Non-contiguous rows (a padded stride) go through as they are — the
    library copies padded rows; anything the library cannot read (a
    channel-first view, overlapping rows) is made contiguous first.
    """
    a = np.asarray(img)
    if a.dtype != np.uint8:
        raise TypeError(f"image must be uint8, not {a.dtype}")
    if a.ndim != 3 or a.shape[2] not in (3, 4):
        raise ValueError(f"image must be HWC with 3 or 4 channels, not {a.shape}")
    itemsize = a.itemsize
    if a.strides[2] != itemsize or a.strides[1] < a.shape[2] * itemsize:
        a = np.ascontiguousarray(a)
    h, w, c = a.shape
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h, c, a.strides[0]


class Model:
    """A model loaded on a context: CLIP ViT-L/14, GeoCLIP or StreetCLIP.

    :param ctx: the Context to run on (kept alive by the model)
    :param kind: "clip", "streetclip" or "geoclip"
    :param dir: the model folder; None the default one (see model_dir())

    The weights are pinned by size and SHA-256 under $CLIPCL_MODELS or
    $HOME/models; clipcl.fetch() downloads what is missing. StreetCLIP is
    CC-BY-NC-4.0: optional, never required.
    """

    def __init__(self, ctx: Context, kind: str = "clip", dir: str | None = None):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}")
        self.ctx = ctx
        self.kind = kind
        err = _err()
        self._p = lib.clipcl_model_load(
            ctx._p,
            KINDS.index(kind),
            os.fsencode(dir) if dir else None,
            err,
            _ERRLEN,
        )
        if not self._p:
            raise _fail(f"cannot load {kind}", err)

    def close(self) -> None:
        if getattr(self, "_p", None):
            lib.clipcl_model_free(self._p)
            self._p = None

    def __enter__(self) -> Model:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def image_embed(self, img) -> np.ndarray:
        """The 768-float CLIP image embedding of one photo.

        :param img: HWC uint8 array, 3 channels (RGB) or 4 (RGBA, the
            alpha dropped like PIL's convert("RGB"))
        """
        ptr, w, h, c, stride = _image(img)
        out = np.empty(768, np.float32)
        err = _err()
        rc = lib.clipcl_image_embed(
            self._p, ptr, w, h, c, stride, out.ctypes.data_as(ctypes.POINTER(c_float)),
            err,
            _ERRLEN,
        )
        if rc:
            raise _fail("image_embed", err)
        return out

    def text_embed(self, texts) -> np.ndarray:
        """The (n, 768) float32 CLIP text embeddings of n texts
        (CLIP BPE: lower-case cleaning, at most 75 tokens each).
        Not available on GeoCLIP."""
        if isinstance(texts, str):
            texts = [texts]
        enc = [t.encode("utf-8") for t in texts]
        arr = (c_char_p * len(enc))(*enc)
        out = np.empty((len(enc), 768), np.float32)
        err = _err()
        rc = lib.clipcl_text_embed(
            self._p,
            ctypes.cast(arr, ctypes.POINTER(c_char_p)),
            len(enc),
            out.ctypes.data_as(ctypes.POINTER(c_float)),
            err,
            _ERRLEN,
        )
        if rc:
            raise _fail("text_embed", err)
        return out

    def rank(self, img, labels) -> list[tuple[str, float]]:
        """Zero-shot ranking of labels for one photo: (label, probability)
        pairs, most probable first (probabilities sum to 1). Not available
        on GeoCLIP.

        :param img: HWC uint8 array, 3 or 4 channels
        :param labels: the label strings (1 to 64)
        """
        if not 1 <= len(labels) <= 64:
            raise ValueError("rank takes 1 to 64 labels")
        ptr, w, h, c, stride = _image(img)
        enc = [l.encode("utf-8") for l in labels]
        arr = (c_char_p * len(enc))(*enc)
        order = (c_int * len(enc))()
        probs = np.empty(len(enc), np.float32)
        err = _err()
        rc = lib.clipcl_rank(
            self._p,
            ptr,
            w,
            h,
            c,
            stride,
            ctypes.cast(arr, ctypes.POINTER(c_char_p)),
            len(enc),
            order,
            probs.ctypes.data_as(ctypes.POINTER(c_float)),
            err,
            _ERRLEN,
        )
        if rc:
            raise _fail("rank", err)
        return [(labels[i], float(probs[j])) for j, i in enumerate(order)]

    def gallery(self, csv: str | None = None) -> None:
        """Build (or read from the disk cache) the GPS gallery
        clipcl geolocate scores against.

        :param csv: a "LAT,LON" CSV with a header line; None the model's
            default coordinates_100K.csv
        """
        err = _err()
        rc = lib.clipcl_gallery_build(
            self._p, os.fsencode(csv) if csv else None, err, _ERRLEN
        )
        if rc:
            raise _fail("gallery", err)

    def geolocate(self, img, top_k: int = 5) -> list[tuple[float, float, float]]:
        """Geolocate one photo: (lat, lon, probability) triples, most
        probable first. GeoCLIP only.

        :param img: HWC uint8 array, 3 or 4 channels
        :param top_k: how many guesses (1 to 100 000)
        """
        if not 1 <= top_k <= 100000:
            raise ValueError("top_k must be in 1..100000")
        ptr, w, h, c, stride = _image(img)
        preds = (_lib.GeoPred * top_k)()
        err = _err()
        rc = lib.clipcl_geolocate(
            self._p,
            ptr,
            w,
            h,
            c,
            stride,
            top_k,
            preds,
            err,
            _ERRLEN,
        )
        if rc:
            raise _fail("geolocate", err)
        return [(p.lat, p.lon, p.prob) for p in preds]