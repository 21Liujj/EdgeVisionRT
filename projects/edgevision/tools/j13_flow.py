"""J13 offline DROID replay. Frozen 10 Hz 320x192 corpus only. No task labels on target."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import time

FIELDS = ('sample_id', 'video_sha256', 'frames', 'indices', 'image_sha256', 'penultimate_gap')
NAMES = ('person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant '
         'stop_sign parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe '
         'backpack umbrella handbag tie suitcase frisbee skis snowboard sports_ball kite baseball_bat '
         'baseball_glove skateboard surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl '
         'banana apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch potted_plant '
         'bed dining_table toilet tv laptop mouse remote keyboard cell_phone microwave oven toaster sink '
         'refrigerator book clock vase scissors teddy_bear hair_drier toothbrush').split()


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def digest(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for data in iter(lambda: f.read(1048576), b''):
            h.update(data)
    return h.hexdigest()


def index(rows):
    clips, samples = {}, {}
    for r in rows:
        check(set(r) == set(FIELDS), 'blind mapping fields')
        sid, key, n = r['sample_id'], r['video_sha256'], r['frames']
        check(re.fullmatch('[0-9a-f]{16}', sid) and sid not in samples, 'duplicate or invalid ID')
        check(all(re.fullmatch('[0-9a-f]{64}', v) for v in (key, r['image_sha256'])), 'hash')
        check(type(n) is int and n >= 6 and type(r['penultimate_gap']) is bool, 'timebase')
        ix = r['indices']
        check(len(ix) == 6 and ix == sorted(set(ix)) and ix[0] == 0 and ix[-1] == n-1
              and all(type(i) is int for i in ix), 'panel indices')
        meta = {k: r[k] for k in FIELDS if k != 'sample_id'}
        check(clips.setdefault(key, meta) == meta, 'inconsistent source')
        samples[sid] = key
    check(clips, 'empty')
    return clips, samples


def stamp(meta, i):
    # Source PTS audited by J13. Some last frames follow a two-tick gap.
    return (i + int(i == meta['frames']-1 and meta['penultimate_gap'])) * 100000000


def prepare(source, media, out):
    rows = [json.loads(line) for line in source.read_text(encoding='utf8').splitlines()]
    mapping = [{k: r[k] for k in FIELDS} for r in rows]
    index(mapping)
    out.mkdir(parents=True, exist_ok=False)
    (out/'clips').mkdir()
    for r in rows:
        src = media / ('rr%05d.mp4' % r['row'])
        check(r['fps'] == 10 and [round(t*1e9) for t in r['pts_s']] ==
              [stamp(r, i) for i in r['indices']], 'unexpected PTS')
        dest = out/'clips'/(r['video_sha256']+'.mp4')
        check(digest(src) == r['video_sha256'], 'source video digest')
        if not dest.exists():
            shutil.copyfile(src, dest)
    (out/'mapping.json').write_text(json.dumps(mapping), encoding='utf8')


def iou(a, b):
    def area(x):
        return max(0, x[2]-x[0]) * max(0, x[3]-x[1])
    overlap = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return overlap / (area(a)+area(b)-overlap)


class Tracker:
    """Class-constrained greedy IoU. Preserve two missed frames. Never emit predictions."""
    def __init__(self):
        self.active = {}
        self.next_id = 1

    def step(self, i, detections):
        self.active = {k: t for k, t in self.active.items() if i-t['end'] <= 3}
        pairs = [(-iou(d[3:], t['box']), k, j) for j, d in enumerate(detections)
                 for k, t in self.active.items() if t['cls'] == d[1]]
        matches, used = {}, set()
        for neg, k, j in sorted(pairs):
            if neg <= -.3 and k not in used and j not in matches:
                matches[j] = k
                used.add(k)
        tracks = []
        for j, (_, cls, score, *box) in enumerate(detections):
            if j not in matches:
                matches[j] = self.next_id
                self.next_id += 1
            k = matches[j]
            count = self.active.get(k, {}).get('hits', 0) + 1
            self.active[k] = dict(cls=cls, hits=count, box=box, end=i)
            tracks.append(dict(track_id=k, class_id=cls, score=score, box=box,
                               anchor_px=[(box[0]+box[2])/2, box[3]], visible=True,
                               confirmed=count >= 3, conflicted=False, identity='unknown'))
        return tracks


def detect(mapping, clips, engine, out):
    import cv2
    import numpy as np
    from j01_ptq_eval import predict
    from yolo_reference import letterbox, decode
    raw = mapping.read_bytes()
    videos, samples = index(json.loads(raw))
    out.mkdir(parents=True, exist_ok=False)
    (out/'mapping.json').write_bytes(raw)
    path = out/'tracks.jsonl'
    total = boxes = empty = invalid = 0
    cv2.setNumThreads(1)
    start = time.monotonic()
    with predict(engine) as infer, path.open('xb') as f:
        for key, meta in sorted(videos.items()):
            video = clips/(key+'.mp4')
            check(digest(video) == key, 'video hash')
            tracker, cap = Tracker(), cv2.VideoCapture(str(video))
            try:
                check(cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-10) < .01, 'decoder')
                for i in range(meta['frames']):
                    ok, frame = cap.read()
                    check(ok and frame.shape == (192, 320, 3), f'decode: {key} frame {i}')
                    chw, geom = letterbox(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    y = infer(chw[None].astype(np.float32)/np.float32(255))
                    ds = decode(y, geom)
                    valid = [d for d in ds if d[5] > d[3] and d[6] > d[4]]
                    invalid += len(ds)-len(valid)
                    tracks = tracker.step(i, valid)
                    row = dict(session=key, generation=1, frame_id=i, t_ns=stamp(meta, i),
                               size=[320, 192], hands=[], tracks=tracks)
                    f.write((json.dumps(row, allow_nan=False)+'\n').encode())
                    total += 1
                    boxes += len(tracks)
                    empty += int(not tracks)
                check(not cap.read()[0], 'extra frames')
            finally:
                cap.release()
            print('frames', total, flush=True)
    report = dict(videos=len(videos), tasks=len(samples), frames=total, boxes=boxes,
                  empty_frames=empty, degenerate_boxes_discarded=invalid,
                  offline_seconds=time.monotonic()-start, tracks_sha256=digest(path),
                  mapping_sha256=digest(out/'mapping.json'), engine_sha256=digest(engine),
                  code_sha256=digest(Path(__file__)), opencv=cv2.__version__)
    (out/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps(report))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='mode', required=True)
    for mode, args in [('prepare', ('source', 'media')), ('detect', ('mapping', 'clips', 'engine'))]:
        child = sub.add_parser(mode)
        for arg in (*args, 'out'):
            child.add_argument('--'+arg, type=Path, required=True)
    params = vars(ap.parse_args())
    (prepare if params.pop('mode') == 'prepare' else detect)(**params)
