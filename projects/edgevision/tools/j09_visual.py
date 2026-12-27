"""Causal robot-video detector/propagation experiments. No task instructions or labels."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time

import j09_motion as motion
from j09_power import integrate, rails
from j09_task_replay import sample_rail
from j13_flow import check, digest, index, stamp, Tracker

MODES = ('B0', 'B1', 'B2', 'L', 'G', 'T')
WATCH = (39, 41, 45)  # COCO bottle, cup, bowl
CLOCK = time.monotonic_ns


def guard(scores, previous, visible):
    # The signal comes only from the previous *inference*. Scores are not detections.
    if previous-visible:
        return 'loss'
    if any(.08 <= p <= .45 for p in scores):
        return 'uncertain'
    return None


class Vision:
    def __init__(self, mode, infer, decoder):
        import cv2
        import numpy as np
        import yolo_reference
        self.cv, self.np, self.letterbox = cv2, np, yolo_reference.letterbox
        self.mode, self.infer, self.decode = mode, infer, decoder
        self.last = -1
        self.reset()

    def reset(self):
        self.old, self.tracks, self.block = None, [], None
        self.tracker = Tracker()
        self.skips = 0

    def decide(self, i, end):
        if self.mode == 'B0' or self.old is None or end:
            return 'required'
        if self.mode == 'B1':
            return 'stride' if i % 3 == 0 else None
        if self.skips >= 2:
            return 'periodic'
        if not self.tracks or not all(t['confirmed'] for t in self.tracks):
            return 'unstable'
        return self.block

    def step(self, bgr, i, end):
        import j09_adaptive
        cv, np = self.cv, self.np
        check(i > self.last, 'frame sequence')
        if i != self.last+1:
            self.reset()
        self.last = i
        reason = self.decide(i, end)
        gray = cv.cvtColor(bgr,cv.COLOR_BGR2GRAY) if self.mode != 'B0' else None
        source = 'yolo'
        timing = {}
        if not reason:
            start = CLOCK()
            if not self.tracks:
                moved, reason = [], 'track'
            elif self.mode == 'T':
                moved, reason = motion.template(cv,np,self.old,gray,self.tracks)
            elif self.mode in ('B1','B2'):
                # Preserve the historical strict-border policy at either input height.
                if gray.shape == (192,320):
                    moved, reason = j09_adaptive.transport(cv,np,self.old,gray,self.tracks)
                else:
                    moved, reason = motion.transport(cv,np,self.old,gray,self.tracks,strict=True)
            else:
                moved, reason = motion.transport(cv,np,self.old,gray,self.tracks)
            if reason == 'track':
                if self.mode in ('L','G','T'):
                    motion.sync(self.tracker, moved)
                self.tracks = moved
                self.skips += 1
                source = 'template' if self.mode == 'T' else 'lk'
            timing['propagate'] = CLOCK()-start
        self.old = gray
        if source == 'yolo':
            t0 = CLOCK()
            chw, geom = self.letterbox(cv.cvtColor(bgr,cv.COLOR_BGR2RGB))
            x = chw[None].astype(np.float32)/np.float32(255)
            t1 = CLOCK()
            raw = self.infer(x)
            t2 = CLOCK()
            ds = self.decode(raw, geom)
            t3 = CLOCK()
            old_classes = {t['class_id'] for t in self.tracks} & set(WATCH)
            self.tracks = self.tracker.step(i,[d for d in ds if d[5] > d[3] and d[6] > d[4]])
            if self.mode in ('G','T'):
                scores = [float(raw.reshape(84,8400)[4+c].max()) for c in WATCH]
                self.block = guard(scores, old_classes, {t['class_id'] for t in self.tracks})
            self.skips = 0
            timing.update(pre=t1-t0, trt_copy=t2-t1, decode=t3-t2, association=CLOCK()-t3)
        return source, reason, timing


def distribution(values):
    seq = sorted(values)
    n = len(seq)
    return dict(n=n, mean=sum(seq)/n, **{'p'+str(q):seq[(n*q+99)//100-1] for q in (50,95,99)})


def inputs(a):
    if a.mapping:
        videos, samples = index(json.loads(a.mapping.read_bytes()))
        return videos, len(samples), (192,320)
    videos = {}
    for path in sorted(a.clips.glob('*.mp4')):
        key = digest(path)
        check(key == path.stem and key not in videos, 'anonymous file name')
        import cv2
        cap = cv2.VideoCapture(str(path))
        try:
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            check(cap.isOpened() and n >= 5, 'video')
            videos[key] = dict(frames=n,penultimate_gap=False)
        finally:
            cap.release()
    check(videos, 'no clips')
    return videos, 0, (180,320)


def save(out, frames, videos, shape, main):
    temporal, reasons, sources = {}, Counter(), Counter()
    n_box = n_empty = 0
    with (out/'tracks.jsonl' if main else out/'predictions.jsonl').open('xb') as f:
        for key, i, source, reason, tracks, timing in frames:
            for k,v in timing.items():
                temporal.setdefault(k,[]).append(v/1e6)
            reasons[reason] += 1
            sources[source] += 1
            n_box += len(tracks)
            n_empty += not tracks
            if main:
                # Keep the live ID and confirmation count. Never count propagation as a fresh detection.
                row = dict(session=key, generation=1, frame_id=i, t_ns=stamp(videos[key],i),
                           size=list(reversed(shape)), hands=[], source=source, tracks=tracks)
            else:
                row = dict(video_sha256=key, frame_id=i, source=source,
                           boxes=[[t['class_id'],*t['box']] for t in tracks],
                           age_us=(timing['service']+999)//1000)
            f.write((json.dumps(row, allow_nan=False)+'\n').encode())
    return dict(counts=reasons, sources=sources, boxes=n_box, empty_frames=n_empty,
                stages_ms={k:distribution(v) for k,v in temporal.items()},
                **{('tracks_sha256' if main else 'predictions_sha256'):digest(Path(f.name))})


def run(a):
    import cv2
    import yolo_reference as base
    from j01_ptq_eval import predict
    videos, tasks, shape = inputs(a)
    files = {k:a.clips/(k+'.mp4') for k in sorted(videos)}
    for k, p in files.items():
        check(digest(p) == k,'video changed')
    decoder = base.decode
    if a.lib:
        from j09_candidates import load
        decoder = load(a.lib)
    cv2.setNumThreads(1)
    a.out.mkdir(parents=True, exist_ok=False)
    if a.mapping:
        (a.out/'mapping.json').write_bytes(a.mapping.read_bytes())
    records = []
    with predict(a.engine) as infer, ThreadPoolExecutor(max_workers=1) as pool:
        cap = cv2.VideoCapture(str(next(iter(files.values()))))
        try:
            warm = Vision('B0',infer,decoder)
            for i in range(5):
                warm.step(cap.read()[1],i,False)
        finally:
            cap.release()
        stop = threading.Event()
        power = pool.submit(sample_rail,rails(Path('/sys/class/hwmon')),stop)
        try:
            time.sleep(.18)
            start = CLOCK()
            for key, path in files.items():
                runner = Vision(a.mode,infer,decoder)
                n = videos[key]['frames']
                cap = cv2.VideoCapture(str(path))
                try:
                    check(cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-10)<.01, 'fps')
                    for i in range(n):
                        begin = CLOCK()
                        ok, bgr = cap.read()
                        check(ok and bgr.shape == (*shape,3),'frame')
                        source, reason, timing = runner.step(bgr,i,i==n-1)
                        timing['service'] = CLOCK()-begin
                        records.append((key,i,source,reason,runner.tracks,timing))
                    check(not cap.read()[0], 'trailing frame')
                finally:
                    cap.release()
            end = CLOCK()
            time.sleep(.16)
        finally:
            stop.set()
        energy = integrate([[t-start,mv,ma] for t,mv,ma in power.result()],end-start,None)
    report = save(a.out,records,videos,shape,bool(a.mapping))
    (a.out/'power.json').write_text(json.dumps(energy),encoding='utf8')
    report.update(mode=a.mode, frames=len(records), videos=len(videos), tasks=tasks,
                  engine_sha256=digest(a.engine), lib_sha256=digest(a.lib) if a.lib else None,
                  mapping_sha256=digest(a.mapping) if a.mapping else None,
                  code_sha256=digest(Path(__file__)), motion_sha256=digest(Path(motion.__file__)),
                  power_sha256=digest(a.out/'power.json'), seconds=(end-start)/1e9, joules=energy['joules'])
    (a.out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(a.mode,len(records),report['sources'],round(report['joules'],2),report['stages_ms']['service'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('engine','clips','mapping','out','lib'):
        ap.add_argument('--'+name,type=Path,required=name not in ('mapping','lib'))
    ap.add_argument('--mode',choices=MODES,required=True)
    run(ap.parse_args())
