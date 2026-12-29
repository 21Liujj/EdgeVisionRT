"""Blind, offline RoboInter box replay. No annotations, tracking, masks or service timers."""
import argparse
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np

import yolo_reference as yolo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'perception'))
from edgevision_perception import rtmdet_boxes as rtm

WATCH = (39, 41, 45)
FLOOR = .05


@contextmanager
def predictor(kind, model, out, info):
    if model.suffix == '.onnx':
        import onnxruntime as ort
        from j01_host_reference import provider_kernels
        ort.preload_dlls()
        options = ort.SessionOptions()
        options.enable_profiling = True
        options.profile_file_prefix = str(out/'probe')
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(model), sess_options=options,
                                       providers=[('CUDAExecutionProvider', {'use_tf32': '0'})])
        if session.get_providers()[0] != 'CUDAExecutionProvider':
            raise RuntimeError('CUDA session unavailable')
        info.update(ort=ort.__version__, backend='ORT CUDA', tf32=False)
        inp, names = ('images', ['output0']) if kind == 'yolo' else ('input', rtm.OUTPUT_NAMES)

        def forward(x):
            outputs = session.run(names, {inp: x})
            if 'first_frame_kernels' not in info:
                counts = provider_kernels(session.end_profiling())
                if not counts.get('CUDAExecutionProvider'):
                    raise RuntimeError('No CUDA kernel in the first frame')
                info['first_frame_kernels'] = counts
            return outputs[0] if kind == 'yolo' else dict(zip(names, outputs))

        yield forward
    elif model.suffix == '.engine':
        import tensorrt as trt
        info.update(backend='TensorRT', trt=trt.__version__)
        if kind == 'yolo':
            from j01_ptq_eval import predict
            with predict(model) as forward:
                yield forward
        else:
            from edgevision_perception.trt_runner import Engine
            engine = Engine(model)
            yield lambda x: engine({'input': x})
    else:
        raise ValueError('Expected an ONNX model or a TensorRT engine')


def prepare(kind, image):
    if kind == 'yolo':
        chw, meta = yolo.letterbox(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        return chw[None].astype(np.float32)/np.float32(255), meta
    x, meta = rtm.preprocess(image)
    return np.ascontiguousarray(x), meta


def candidates(raw, meta):
    # Retain pre-NMS alternatives for all three task classes, without knowing the target.
    x = np.asarray(raw, np.float32).reshape(84, 8400)
    scores = x[4:]
    watched = scores[list(WATCH)]
    ids = np.flatnonzero(watched.max(axis=0) > np.float32(FLOOR))
    xy, wh = x[:2, ids].T, x[2:4, ids].T
    b = np.concatenate([xy-wh/2, xy+wh/2], axis=1)
    b[:, [0, 2]] -= meta['left']
    b[:, [1, 3]] -= meta['top']
    b /= meta['scale']
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, meta['width'])
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, meta['height'])
    return [[int(scores[:, i].argmax()), *map(float, watched[:, i]), *map(float, box)]
            for i, box in zip(ids, b) if box[2] > box[0] and box[3] > box[1]]


def result(kind, raw, meta):
    if kind == 'yolo':
        # Confidence-sorted class-wise NMS: discarding the low tail afterwards
        # cannot suppress a higher score. Cross-check against frozen B0 on replay.
        rows = [d[1:] for d in yolo.decode(raw, meta, confidence=FLOOR)]
        pre = candidates(raw, meta)
    else:
        if not all(np.isfinite(raw[name]).all() for name in rtm.OUTPUT_NAMES if name.startswith(('cls', 'reg'))):
            raise ValueError('Nonfinite RTMDet box outputs')
        rows = [[d['class_id'], d['score'], *map(float, rtm.to_source_box(d['box'], meta))]
                for d in rtm.decode_boxes(raw, score_thr=FLOOR)]
        pre = []
    return dict(boxes=[b for b in rows if b[4] > b[2] and b[5] > b[3]], pre=pre)


def tiled(image, infer):
    # Two fixed squares with 40 px overlap, no label-derived ROI or cross-tile NMS.
    digest, rows = sha256(), []
    for left in (0, 140):
        x, meta = prepare('yolo', image[:, left:left+180])
        digest.update(x)
        for _, cls, score, x1, y1, x2, y2 in yolo.decode(infer(x), meta, confidence=FLOOR):
            if x2 > x1 and y2 > y1:
                rows.append([cls, score, x1+left, y1, x2+left, y2])
    return dict(boxes=rows, pre=[], tensor=digest.hexdigest())


def scalar_ffmpeg():
    """Process-local FFmpeg reference path for the Linux OpenCV wheel, before any video opens."""
    import ctypes
    import os
    # Require the single already-loaded avutil library linked by this cv2 wheel.
    paths = {Path(line.split()[-1]) for line in Path('/proc/self/maps').read_text().splitlines()
             if '/libavutil-' in line and 'opencv_python' in line}
    if len(paths) != 1:
        raise RuntimeError('Expected one bundled OpenCV avutil library')
    lib = ctypes.CDLL(str(paths.pop()), mode=os.RTLD_NOLOAD)
    lib.av_force_cpu_flags.argtypes = [ctypes.c_int]
    lib.av_force_cpu_flags.restype = None
    lib.av_force_cpu_flags(0)
    if lib.av_get_cpu_flags() != 0:
        raise RuntimeError('FFmpeg scalar path unavailable')
    return Path(lib._name).name


def run(kind, model, clips, out, ffmpeg_scalar=False):
    cv2.setNumThreads(1)
    files = sorted(f for folder in clips for f in folder.glob('*.mp4'))
    if not files or len({f.stem for f in files}) != len(files):
        raise ValueError('Empty or duplicate video list')
    out.mkdir(parents=True, exist_ok=False)
    info = dict(model=yolo.sha(model), detector=kind, floor=FLOOR, watch=WATCH,
                opencv=cv2.__version__, numpy=np.__version__, videos={})
    if ffmpeg_scalar:
        info['scalar_avutil'] = scalar_ffmpeg()
    path = out/'boxes.jsonl.gz'
    with predictor('yolo' if kind == 'tiles' else kind, model, out, info) as infer, gzip.open(path, 'xt', compresslevel=1) as stream:
        for f in files:
            if yolo.sha(f) != f.stem:
                raise ValueError('Video SHA mismatch')
            cap = cv2.VideoCapture(str(f))
            n = 0
            try:
                while True:
                    ok, image = cap.read()
                    if not ok:
                        break
                    if image.shape != (180, 320, 3):
                        raise ValueError('Unexpected RoboInter resolution')
                    record = dict(video=f.stem, frame=n, bgr=sha256(image).hexdigest())
                    if kind == 'tiles':
                        record.update(tiled(image, infer))
                    else:
                        x, meta = prepare(kind, image)
                        record.update(tensor=sha256(x).hexdigest())
                        record.update(result(kind, infer(x), meta))
                    stream.write(json.dumps(record, allow_nan=False, separators=(',', ':'))+'\n')
                    n += 1
                if not n or n != int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
                    raise ValueError('Incomplete video')
            finally:
                cap.release()
            info['videos'][f.stem] = n
            print(kind, len(info['videos']), f.stem[:10], n, flush=True)
    info['sha256'] = yolo.sha(path)
    yolo.save(out/'run.json', info)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind', choices=['yolo', 'rtm', 'tiles'], required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--clips', type=Path, nargs='+', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--ffmpeg-scalar', action='store_true')
    run(**vars(p.parse_args()))
