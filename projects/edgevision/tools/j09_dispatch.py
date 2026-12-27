"""Bounded task planning, telemetry and a single-owner C++ detector/flow scheduler."""
from collections import Counter, defaultdict
from ctypes import CDLL, c_int
import json
from pathlib import Path
import time
import threading

import j09_adaptive as lk
from j13_flow import check, digest, Tracker

MODES = ('B0','B1','B2','O1','O2')
DETECT, TRACK, DROP = range(3)


def plans(blind, file, samples, videos):
    """A video can have several tasks. Protect any precise task, use eco only by consensus."""
    from j13_vlm import validate
    from j10_grounding import parse_json
    manifest = blind/'inputs.jsonl'
    info = parse_json(file.read_bytes())
    check(info['inputs_sha256'] == digest(manifest) and info['model'] == 'Qwen3-VL-2B-Instruct',
          'unbound plan')
    rows = [parse_json(s) for s in manifest.read_bytes().splitlines()]
    values = info['profiles']
    check(set(values) == set(samples) and len(rows) == len(samples) and
          len({r['sample_id'] for r in rows}) == len(rows), 'plan coverage')
    by_video = defaultdict(list)
    for row in rows:
        validate(row)
        sid = row['sample_id']
        check(sid in values and type(values[sid]) is int and values[sid] in (0,1,2), 'profile')
        key = samples[sid]
        check(row['layout'] == 'six' and row['image_sha256'] == videos[key]['image_sha256'], 'panel')
        by_video[key].append((values[sid], sid, row['task']))
    rank = {1: 0, 0: 1, 2: 2}
    return {key:min(items, key=lambda x:(rank[x[0]], x[1])) for key,items in by_video.items()}


def load_native(library):
    choose = CDLL(str(library.resolve(strict=True))).ev_j09_choose
    choose.argtypes = [c_int]*12
    choose.restype = c_int
    return choose


def gpu_load():
    # Tegra GPU load is reported in permille. Unknown values are never treated as idle.
    for p in Path('/sys/class/devfreq').glob('*.gpu/device/load'):
        try:
            n = int(p.read_bytes() or b'')
            if 0 <= n <= 1000:
                return (n+5)//10
        except (OSError, ValueError):
            pass
    return None


class Sensors:
    def __init__(self):
        from edgevision_agent.diag_policy import Monitor
        self.source, self.stop = Monitor(), threading.Event()
        self.row = {}
        self.worker = threading.Thread(target=self.loop, daemon=True)

    def sample(self):
        data = self.source.sample()
        self.row = dict(data, gpu_percent=gpu_load())

    def loop(self):
        while not self.stop.wait(.20):
            self.sample()

    def __enter__(self):
        self.sample()
        self.worker.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.worker.join(timeout=2)

    def read(self):
        row = self.row
        if not 0 <= time.monotonic_ns()-row['sampled_mono_ns'] <= 1_000_000_000:
            return {}
        return row


def counters(row):
    return tuple(-1 if row.get(k) is None else round(row[k]) for k in
                 ('cpu_percent','gpu_percent','temp_c','mem_available_mib'))


class Dispatcher:
    """No accelerator calls leave this thread. Every clip has its own state."""
    def __init__(self, choose, mode, profile, infer):
        import cv2
        import numpy as np
        import yolo_reference
        self.cv, self.np, self.yolo = cv2,np,yolo_reference
        self.choose, self.infer = choose, infer
        self.mode = MODES.index(mode)
        self.profile = profile if mode == 'O2' else 0
        self.cost_us = 13000
        self.last_id = -1
        self.reset()

    def reset(self):
        self.tracker, self.tracks = Tracker(), []
        self.gray = None
        self.skipped = 0
        self.hold = 0

    def changed(self, gray):
        if self.gray is None or not self.tracks:
            return False
        # Only use current pixels and the previous boxes, never the next frame or task label.
        diff = self.cv.absdiff(self.gray, gray)
        for tr in self.tracks:
            x,y,u,v = (int(n) for n in tr['box'])
            roi = diff[y:v,x:u]
            if roi.size >= 64 and self.cv.mean(roi)[0] >= 6:
                return True
        return False

    def step(self, frame, i, last, due_ns, backlog, row, online):
        check(i > self.last_id, 'duplicate frame')
        if i != self.last_id+1:
            self.reset()
        self.last_id = i
        cv = self.cv
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) if self.mode else None
        if self.profile == 1 and self.changed(gray):
            self.hold = 2
        stable = bool(self.tracks) and all(t['confirmed'] for t in self.tracks)
        flags = (int(bool(self.tracks)) | (2*int(stable)) | (4*int(last)) |
                 (8*int(self.hold > 0)) | (16*int(online)))
        self.hold = max(0,self.hold-1)
        age = (time.monotonic_ns()-due_ns)//1000
        check(age >= 0, 'early frame')
        metrics = counters(row)
        rc = self.choose(self.mode,i,self.skipped,flags,backlog,age,self.cost_us,*metrics,self.profile)
        check(rc >= 0 and (rc&3) != 3, 'policy rejected input')
        decision = rc & 3
        if decision == DROP:
            self.reset()
            return 'drop', rc, age
        reason = 'detect'
        if decision == TRACK:
            if self.tracks:
                self.tracks, reason = lk.transport(cv, self.np, self.gray, gray, self.tracks)
            else:
                # Fixed stride arm propagates an empty set until its next key frame.
                reason = 'track'
        self.gray = gray
        if reason == 'track':
            self.skipped += 1
        else:
            start = time.monotonic_ns()
            chw, geom = self.yolo.letterbox(cv.cvtColor(frame, cv.COLOR_BGR2RGB))
            y = self.infer(chw[None].astype(self.np.float32)/self.np.float32(255))
            ds = self.yolo.decode(y, geom)
            self.tracks = self.tracker.step(i, [d for d in ds if d[5]>d[3] and d[6]>d[4]])
            self.cost_us = (7*self.cost_us+(time.monotonic_ns()-start)//1000)//8
            self.skipped = 0
        return reason, rc, age
