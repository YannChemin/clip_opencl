"""ctypes declarations of libclipcl (include/clipcl.h).

MODULE:     clipcl._lib
AUTHOR(S):  Yann Chemin
PURPOSE:    Load libclipcl.so.0 and declare the structures and functions of
            its public header, so that the Python module calls the library
            directly. The structures must match include/clipcl.h field for
            field; ABI_VERSION must match CLIPCL_ABI_VERSION.

SPDX-License-Identifier: Unlicense
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
from ctypes import (
    CFUNCTYPE,
    POINTER,
    c_char_p,
    c_double,
    c_float,
    c_int,
    c_longlong,
    c_size_t,
    c_uint8,
    c_void_p,
)

# The binary interface these declarations were written for.
ABI_VERSION = 0

PROGRESS_FN = CFUNCTYPE(None, c_void_p, c_double, c_char_p)
LOG_FN = CFUNCTYPE(None, c_void_p, c_int, c_char_p)
CONFIRM_FN = CFUNCTYPE(c_int, c_void_p, c_char_p, c_longlong)
FETCH_PROGRESS_FN = CFUNCTYPE(None, c_void_p, c_double, c_char_p)


class CtxOptions(ctypes.Structure):
    _fields_ = [
        ("device", c_char_p),
        ("profile", c_int),
        ("precision", c_int),
        ("verbose", c_int),
        ("progress", PROGRESS_FN),
        ("log", LOG_FN),
        ("user", c_void_p),
    ]


class FetchOptions(ctypes.Structure):
    _fields_ = [
        ("offline", c_int),
        ("yes", c_int),
        ("confirm", CONFIRM_FN),
        ("progress", FETCH_PROGRESS_FN),
        ("user", c_void_p),
    ]


class GeoPred(ctypes.Structure):
    _fields_ = [("lat", c_float), ("lon", c_float), ("prob", c_float)]


def _load() -> ctypes.CDLL:
    name = (
        os.environ.get("CLIPCL_LIBRARY")
        or ctypes.util.find_library("clipcl")
        or "libclipcl.so.0"
    )
    try:
        return ctypes.CDLL(name)
    except OSError as exc:
        raise ImportError(
            f"cannot load libclipcl ({name}): install the libclipcl0 "
            "package, or set CLIPCL_LIBRARY"
        ) from exc


lib = _load()
libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")

_ERR = (c_char_p, c_size_t)
_SIGNATURES = {
    "clipcl_version": (c_char_p, ()),
    "clipcl_abi_version": (c_int, ()),
    "clipcl_ctx_options_default": (None, (POINTER(CtxOptions),)),
    "clipcl_ctx_create": (c_void_p, (POINTER(CtxOptions), *_ERR)),
    "clipcl_ctx_destroy": (None, (c_void_p,)),
    "clipcl_ctx_device_name": (c_char_p, (c_void_p,)),
    "clipcl_ctx_platform_name": (c_char_p, (c_void_p,)),
    "clipcl_ctx_profile": (c_int, (c_void_p,)),
    "clipcl_ctx_profile_reason": (c_char_p, (c_void_p,)),
    "clipcl_profile_name": (c_char_p, (c_int,)),
    "clipcl_profile_parse": (c_int, (c_char_p,)),
    "clipcl_precision_parse": (c_int, (c_char_p,)),
    "clipcl_model_kind_name": (c_char_p, (c_int,)),
    "clipcl_list_devices": (c_int, (c_void_p,)),
    "clipcl_print_profile": (None, (c_void_p,)),
    "clipcl_default_models_dir": (c_int, (c_char_p, c_size_t)),
    "clipcl_model_dir": (c_int, (c_int, c_char_p, c_char_p, c_size_t)),
    "clipcl_models_present": (c_int, (c_int, c_char_p, POINTER(c_int), POINTER(c_int))),
    "clipcl_models_fetch": (c_int, (c_void_p, c_int, c_char_p, POINTER(FetchOptions), *_ERR)),
    "clipcl_model_load": (c_void_p, (c_void_p, c_int, c_char_p, *_ERR)),
    "clipcl_model_free": (None, (c_void_p,)),
    "clipcl_image_embed": (
        c_int,
        (c_void_p, POINTER(c_uint8), c_int, c_int, c_int, c_int, POINTER(c_float), *_ERR),
    ),
    "clipcl_text_embed": (c_int, (c_void_p, POINTER(c_char_p), c_int, POINTER(c_float), *_ERR)),
    "clipcl_rank": (
        c_int,
        (
            c_void_p,
            POINTER(c_uint8),
            c_int,
            c_int,
            c_int,
            c_int,
            POINTER(c_char_p),
            c_int,
            POINTER(c_int),
            POINTER(c_float),
            *_ERR,
        ),
    ),
    "clipcl_gallery_build": (c_int, (c_void_p, c_char_p, *_ERR)),
    "clipcl_geolocate": (
        c_int,
        (c_void_p, POINTER(c_uint8), c_int, c_int, c_int, c_int, c_int, POINTER(GeoPred), *_ERR),
    ),
}

for _name, (_restype, _argtypes) in _SIGNATURES.items():
    _fn = getattr(lib, _name)
    _fn.restype = _restype
    _fn.argtypes = _argtypes
del _name, _restype, _argtypes, _fn