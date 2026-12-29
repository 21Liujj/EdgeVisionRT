"""Anonymous fixed center crop for the J04 small-bottle ablation (no labels)."""
import argparse
from hashlib import sha256
import gzip
import json
from pathlib import Path

import cv2
import numpy as np

import j04_robot_probe as probe
from j09_object_score import check


def top_bottle(raw, meta):
    """One highest-scoring small bottle from a separate, class-only head readout."""
    best = None
    for stride in probe.rtm.STRIDES:
        logits = raw[f'cls{stride}'][0, 39].astype(np.float32)
        check(np.isfinite(logits).all(), 'nonfinite bottle score')
        ys, xs = np.nonzero(logits > np.log(.05/.95))
        if not len(xs):
            continue
        reg = raw[f'reg{stride}'][0].astype(np.float32)
        check(np.isfinite(reg).all(), 'nonfinite regression')
        for y, x in zip(ys, xs):
            logit = float(logits[y, x])
            conf = 1. / (1. + np.exp(-logit))
            if conf <= .05 or (best is not None and best[1] >= conf):
                continue
            l, t, r, b = reg[:, y, x]
            u, v = x*stride, y*stride
            rect = np.array([u-l, v-t, u+r, v+b])
            left, top, right, bottom = probe.rtm.to_source_box(rect, meta)
            if 0 < min(right-left, bottom-top) < 16:
                best = [39, float(conf), float(left+70), float(top), float(right+70), float(bottom)]
    return [] if best is None else [best]


def run(model, clips, out, ffmpeg_scalar):
    cv2.setNumThreads(1)
    paths = sorted(p for folder in clips for p in folder.glob('*.mp4'))
    check(paths and len({p.stem for p in paths}) == len(paths), 'missing or duplicate clips')
    out.mkdir(exist_ok=False, parents=True)
    info = dict(detector='center', model=probe.yolo.sha(model), floor=.05,
                watch=probe.WATCH, roi=[70, 0, 250, 180], videos={})
    if ffmpeg_scalar:
        info['scalar_avutil'] = probe.scalar_ffmpeg()
    data = out/'boxes.jsonl.gz'
    with probe.predictor('rtm', model, out, info) as infer, gzip.open(data, 'xt') as f:
        for p in paths:
            check(probe.yolo.sha(p) == p.stem, 'clip changed')
            cap = cv2.VideoCapture(str(p))
            n = 0
            try:
                while True:
                    ok, im = cap.read()
                    if not ok:
                        break
                    check(im.shape == (180, 320, 3), 'unrecognized frame geometry')
                    x, meta = probe.prepare('rtm', im[:, 70:250])
                    row = dict(video=p.stem, frame=n, tensor=sha256(x).hexdigest(),
                               bgr=sha256(im).hexdigest(), pre=[], boxes=top_bottle(infer(x), meta))
                    f.write(json.dumps(row, allow_nan=False)+'\n')
                    n += 1
                check(n > 0 and n == int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 'truncated clip')
            finally:
                cap.release()
            info['videos'][p.stem] = n
            print('center', len(info['videos']), n, flush=True)
    info['sha256'] = probe.yolo.sha(data)
    probe.yolo.save(out/'run.json', info)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--clips', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--ffmpeg-scalar', action='store_true')
    run(**vars(parser.parse_args()))
