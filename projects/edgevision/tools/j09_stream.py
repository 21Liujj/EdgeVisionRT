"""Jetson deadline probe. Pace the longest public 10 Hz source at 30 Hz.

The producer owns the decoder, the consumer owns TRT. Stop the producer,
join it, reap any review process, then release the sensor and TRT context.
"""
from collections import Counter, deque
import json
import math
from pathlib import Path
import threading
import time

from j09_dispatch import Dispatcher, Sensors, counters, load_native
from j09_matrix import inputs, parser
from j13_flow import check, digest

HZ = 30
SECOND = 1_000_000_000
BUDGET = SECOND // HZ
CUP_CLIP = 'e884d6bafc21de7d63f7263ae39fdf96e42095ad18fb35e4eceb0f7acd7521ca'


class Feed:
    def __init__(self, path, frames):
        self.path, self.frames = path, frames
        self.pending = deque(maxlen=4)
        self.gate, self.stop = threading.Condition(), threading.Event()
        self.done = False
        self.error = None
        self.evicted = []
        self.worker = threading.Thread(target=self.produce, name='decode')

    def produce(self):
        try:
            import cv2
            cap = cv2.VideoCapture(str(self.path))
            try:
                check(cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-10)<.01, 'source fps')
                self.start = time.monotonic_ns()+100_000_000
                for i in range(self.frames):
                    due = self.start+i*SECOND//HZ
                    while time.monotonic_ns() < due:
                        if self.stop.wait(max(0, due-time.monotonic_ns())/SECOND):
                            return
                    if self.stop.is_set():
                        return
                    ok, bgr = cap.read()
                    check(ok and bgr.shape == (192,320,3), 'invalid frame')
                    with self.gate:
                        if len(self.pending) == self.pending.maxlen:
                            self.evicted.append(self.pending.popleft()[0])
                        self.pending.append((i, due, bgr))
                        self.gate.notify()
            finally:
                cap.release()
        except Exception as exc:
            self.error = exc
        finally:
            with self.gate:
                self.done = True
                self.gate.notify_all()

    def __iter__(self):
        while True:
            with self.gate:
                self.gate.wait_for(lambda: self.pending or self.done)
                if self.error:
                    raise self.error
                if not self.pending:
                    return
                item = self.pending.popleft()
            yield item

    def backlog(self):
        with self.gate:
            return len(self.pending)

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.worker.join()


def admit(metrics, resident):
    cpu, gpu, temp, ram = metrics
    return 0 <= cpu < 85 and 0 <= gpu < 85 and 0 <= temp < 80 and ram >= (900 if resident else 4350)


def summarize(rows, evicted, total, elapsed_ns):
    ids = [r['id'] for r in rows] + evicted
    check(sorted(ids) == list(range(total)), 'frame accounting')
    delivered = [r for r in rows if r['reason'] != 'drop']
    timely = [r for r in delivered if r['age_ns'] <= BUDGET]
    ages = sorted(r['age_ns']/1e6 for r in delivered)
    ticks = [0] + [r['id']*SECOND//HZ+r['age_ns'] for r in timely] + [elapsed_ns]
    return dict(input_frames=total, evicted=len(evicted), expired=len(rows)-len(delivered),
                late=len(delivered)-len(timely), on_time=len(timely), on_time_hz=len(timely)*SECOND/elapsed_ns,
                elapsed_ns=elapsed_ns, detections=sum(r['reason'] != 'track' for r in delivered),
                tracked=sum(r['reason'] == 'track' for r in delivered),
                deadline_ns=BUDGET, max_on_time_gap_ms=max(b-a for a,b in zip(ticks,ticks[1:]))/1e6,
                max_backlog=max((r['backlog'] for r in rows), default=0),
                age_ms={str(q):ages[math.ceil(q*len(ages)/100)-1] if ages else None for q in (50,95,99)},
                flags={s:sum(bool(r['rc'] & bit) for r in rows) for bit,s in
                       [(4,'pressure'),(8,'unknown'),(32,'protect')]})


def probe(a, key, path, profile, runner, sensor, review):
    trace, replies = [], []
    previous, next_try = 0, 0
    with Feed(path, a.frames) as feed:
        for i, due, bgr in feed:
            stall = a.stall_ms if i%60 == 20 else 0
            if stall:
                time.sleep(stall/1000)
            if review:
                for r in review.poll(key):
                    replies.append(dict(source=r['frame_id'], received=i, answer=r['answer'],
                                        latency_ms=r['latency_ms'], bridge_ms=r['bridge_ms']))
                    if r['answer'] != 'Y':
                        runner.hold = 2
            backlog, row = feed.backlog(), sensor.read()
            reason, rc, age_us = runner.step(bgr,i,i==a.frames-1,due,backlog,row,True)
            age_ns = time.monotonic_ns()-due
            metrics = counters(row)
            rec = dict(id=i, stall_ms=stall, backlog=backlog, pre_us=age_us, age_ns=age_ns,
                       reason=reason, rc=rc, metrics=metrics)
            if review and reason != 'drop' and age_ns <= BUDGET:
                count = sum(t['class_id'] == 41 for t in runner.tracks)
                trigger = count == 0 or count != previous or bool(rc & 32)
                previous = count
                if (trigger and due >= next_try and not feed.backlog() and
                        admit(metrics, review.resident)):
                    next_try = due+SECOND
                    rec['submitted'] = review.submit(key,i,bgr,'paper cup',due+SECOND)
            trace.append(rec)
        elapsed = max(time.monotonic_ns()-feed.start, a.frames*SECOND//HZ)
    report = summarize(trace,feed.evicted,a.frames,elapsed)
    evidence = dict(rows=trace, evicted=feed.evicted, reviews=replies)
    trace_path = a.out/'trace.json'
    trace_path.write_text(json.dumps(evidence,separators=(',',':')),encoding='utf8')
    report.update(mode=a.mode, profile=profile, clip_sha256=key, paced_hz=HZ, source_hz=10,
                  stall_ms=a.stall_ms, engine_sha256=digest(a.engine), lib_sha256=digest(a.lib),
                  code_sha256=digest(Path(__file__)), trace_sha256=digest(trace_path),
                  answers=Counter(r['answer'] for r in replies))
    return report


def run(a):
    import cv2
    from j01_ptq_eval import predict
    from j09_adaptive import trial
    from j09_review import Review
    _, _, _, clips, plan = inputs(a)
    key = max(clips,key=lambda k:clips[k][1])
    path, n = clips[key]
    profile = plan.get(key, (0,))[0]
    check(1 <= a.frames <= n and 0 <= a.stall_ms <= 500, 'probe limits')
    check(bool(a.vlm) == bool(a.lock), 'review requires --vlm and --lock')
    check(not a.vlm or (key == CUP_CLIP and profile == 1), 'review requires O2 paper cup task')
    a.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    with predict(a.engine) as infer, Sensors() as sensor:
        trial(clips, infer, None, warmup=True)
        runner = Dispatcher(load_native(a.lib),a.mode,profile,infer)
        review = Review(a.vlm,a.out/'worker',a.lock) if a.vlm else None
        try:
            report = probe(a,key,path,profile,runner,sensor,review)
        finally:
            stats = review.close() if review else None
    report.update(review=stats)
    (a.out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    ap = parser()
    ap.description = __doc__
    ap.add_argument('--frames',type=int,default=300)
    ap.add_argument('--stall-ms',type=int,default=0)
    ap.add_argument('--vlm',type=Path)
    ap.add_argument('--lock',type=Path)
    run(ap.parse_args())
