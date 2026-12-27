"""Single-label FP32 YOLO candidate extraction. Keep the reference NMS and geometry."""
import ctypes as ct
from pathlib import Path

import numpy as np

from yolo_reference import decode_candidates


def load(libpath: Path):
    select = ct.CDLL(str(Path(libpath).resolve(strict=True))).ev_j09_candidates
    select.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_float, ct.c_void_p, ct.c_size_t]
    select.restype = ct.c_int

    def fast(raw, geom, confidence=.25):
        x = np.asarray(raw, np.float32).reshape(84, 8400)
        if not x.flags.c_contiguous or not x.flags.aligned:
            x = np.require(x, requirements=['C', 'A'])
        # Call-local scratch keeps concurrent decoders independent while CDLL releases the GIL.
        out = np.empty((2, 8400), dtype=np.int32)
        n = select(x.ctypes.data, x.size, np.float32(confidence), out.ctypes.data, out.size)
        if not 0 <= n <= 8400:
            raise ValueError('INVALID_MODEL_OUTPUT')
        return decode_candidates(x, geom, out[1, :n], out[0, :n])

    return fast
