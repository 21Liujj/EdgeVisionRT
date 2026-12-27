"""M3 letterbox with one fused CPU pass after the original OpenCV resize."""
import ctypes as ct
from pathlib import Path

import cv2
import numpy as np


def load(libpath: Path):
    native = ct.CDLL(str(Path(libpath).resolve(strict=True))).ev_j09_pack
    native.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_int, ct.c_int,
                       ct.c_int, ct.c_void_p, ct.c_size_t]
    native.restype = ct.c_int

    def pack(bgr):
        """Return a fresh NCHW tensor. Retain it until any asynchronous consumer finishes."""
        if (not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or
                bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size):
            raise ValueError('expected nonempty uint8 BGR image')
        h, w = bgr.shape[:2]
        scale = min(640/w, 640/h)
        rw, rh = round(w*scale), round(h*scale)
        if min(rw, rh) == 0:
            raise ValueError('empty resized image')
        left, top = round((640-rw)/2-.1), round((640-rh)/2-.1)
        # INTER_LINEAR is channel-independent. Defer BGR -> RGB to the packing pass.
        resized = np.ascontiguousarray(cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_LINEAR))
        x = np.empty((1, 3, 640, 640), np.float32)
        if native(resized.ctypes.data, resized.nbytes, rw, rh, left, top, x.ctypes.data, x.size):
            raise ValueError('invalid packing layout')
        return x, dict(width=w, height=h, left=left, top=top, scale=scale,
                       resized_width=rw, resized_height=rh)

    return pack
