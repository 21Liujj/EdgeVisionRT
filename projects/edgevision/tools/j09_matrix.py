"""One exhaustive offline J09 arm with no frame drops. No task labels are read."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time

import j09_power
from j09_task_replay import emit, sample_rail
from j09_dispatch import Dispatcher, Sensors, MODES, load_native, plans, counters
from j13_flow import digest, index, check


def inputs(args):
    raw = args.mapping.read_bytes()
    videos, samples = index(json.loads(raw))
    clips = {k: (args.clips/(k+'.mp4'),v['frames']) for k,v in sorted(videos.items())}
    for key, (path, _) in clips.items():
        check(digest(path) == key, 'video hash')
    plan = {}
    if args.mode == 'O2':
        check(args.blind and args.plans, 'O2 requires signed-off task profiles')
        plan = plans(args.blind, args.plans, samples, videos)
    return raw, videos, samples, clips, plan


def run(a):
    import cv2
    from j01_ptq_eval import predict
    from j09_adaptive import trial
    raw, videos, samples, clips, plan = inputs(a)
    choose = load_native(a.lib)
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out/'mapping.json').write_bytes(raw)
    cv2.setNumThreads(1)
    results, counts, states, profiles = {},Counter(),Counter(),Counter()
    with predict(a.engine) as infer, Sensors() as sensor, ThreadPoolExecutor(max_workers=1) as pool:
        trial(clips, infer, None, warmup=True)
        stop = threading.Event()
        monitor = pool.submit(sample_rail, j09_power.rails(Path('/sys/class/hwmon')), stop)
        try:
            time.sleep(.13)
            start = time.monotonic_ns()
            for key, (path, n) in clips.items():
                profile = plan.get(key, (0,))[0]
                profiles[profile] += 1
                runner = Dispatcher(choose,a.mode,profile,infer)
                cap = cv2.VideoCapture(str(path))
                try:
                    check(cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-10)<.01, 'decoder')
                    for i in range(n):
                        due = time.monotonic_ns()
                        ok, bgr = cap.read()
                        check(ok and bgr.shape == (192,320,3), 'frame')
                        # This lossless, sequential pass has no pending producer. See j09_stream for queues.
                        row = sensor.read()
                        reason, rc, _ = runner.step(bgr,i,i==n-1,due,0,row,False)
                        check(reason != 'drop', 'offline drop')
                        counts[reason] += 1
                        for bit, label in [(4,'pressure'),(8,'unknown'),(32,'protect')]:
                            states[label] += int(bool(rc & bit))
                        results[key,i] = reason, [(t['class_id'],t['box']) for t in runner.tracks]
                    check(not cap.read()[0], 'extra frame')
                finally:
                    cap.release()
            end = time.monotonic_ns()
            time.sleep(.16)
        finally:
            stop.set()
        data = [[t-start,v,i] for t,v,i in monitor.result()]
        energy = j09_power.integrate(data, end-start, None)
    report = emit(results,videos,a.out/'tracks.jsonl')
    (a.out/'power.json').write_text(json.dumps(energy), encoding='utf8')
    report.update(mode=a.mode, tasks=len(samples), videos=len(videos), counts=counts, states=states,
                  profiles=profiles, engine_sha256=digest(a.engine), mapping_sha256=digest(a.out/'mapping.json'),
                  lib_sha256=digest(a.lib), code_sha256=digest(Path(__file__)),
                  dispatch_sha256=digest(Path(__file__).with_name('j09_dispatch.py')),
                  plan_sha256=digest(a.plans) if plan else None, seconds=(end-start)/1e9,
                  joules=energy['joules'], power_sha256=digest(a.out/'power.json'))
    (a.out/'summary.json').write_text(json.dumps(report,indent=2), encoding='utf8')
    print(a.mode,counts,states,profiles,report['seconds'],report['joules'],flush=True)


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('engine','mapping','clips','lib','out','blind','plans'):
        ap.add_argument('--'+name, type=Path, required=name not in ('blind','plans'))
    ap.add_argument('--mode', choices=MODES, required=True)
    return ap


if __name__ == '__main__':
    run(parser().parse_args())
