"""Optional MiDaS v2.1 Small on RGB. Scores order pixels inside one image, never metres."""
from pathlib import Path
import sys

import cv2
import numpy as np

from j12_rgbd import digest

MODEL = 'https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx'
ONNX_SHA = '2d8c6cb8f415229daf1eb041024208e2608c9f98e17c81cc7c6ecb449c56fd58'


def prepare(bgr):
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8 or not bgr.size:
        raise ValueError('EXPECTED_BGR')
    # This ONNX already contains Sub/Div for channel normalization.
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    rgb /= np.float32(255)
    x = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


def load(path):
    if path.suffix == '.onnx':
        import onnxruntime as ort
        if digest(path) != ONNX_SHA:
            raise ValueError('MODEL_HASH')
        cfg = ort.SessionOptions()
        cfg.intra_op_num_threads = 2
        cfg.inter_op_num_threads = 1
        session = ort.InferenceSession(str(path), cfg, providers=['CPUExecutionProvider'])
        return lambda x: session.run(['797'], {'0': x})[0]
    if path.suffix != '.engine':
        raise ValueError('EXPECTED_ONNX_OR_ENGINE')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'perception'))
    from edgevision_perception.trt_runner import Engine, trt
    model = Engine(path)
    eng = model.engine
    expected = {'0': (1, 3, 256, 256), '797': (1, 256, 256)}
    if (set(model.names) != set(expected) or set(model.outputs) != {'797'}
            or any(tuple(eng.get_tensor_shape(k)) != v or eng.get_tensor_dtype(k) != trt.float32
                   or eng.get_tensor_format(k) != trt.TensorFormat.LINEAR for k, v in expected.items())):
        raise ValueError('MONO_BINDINGS')
    return lambda x: model({'0': x})['797']


class Relative:
    def __init__(self, infer):
        self.infer = infer

    def step(self, bgr, frame_id):
        y = self.infer(prepare(bgr))
        row = dict(frame_id=frame_id, kind='relative_inverse', valid=False, relative_inv=None)
        if y.shape != (1, 256, 256) or y.dtype != np.float32 or not np.isfinite(y).all():
            return dict(row, reason='BAD_OUTPUT')
        # Some ARM cubic paths add roundoff even when the input is constant.
        # Reject flat network output before interpolation can create a false gradient.
        if float(y.max()) <= float(y.min()):
            return dict(row, reason='NO_ORDER')
        inv = cv2.resize(y[0], (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_CUBIC)
        if not np.isfinite(inv).all() or float(inv.max()) <= float(inv.min()):
            return dict(row, reason='NO_ORDER')
        inv.flags.writeable = False
        return dict(row, valid=True, relative_inv=inv, reason='OK')
