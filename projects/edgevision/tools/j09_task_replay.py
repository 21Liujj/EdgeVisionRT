"""Run one full-corpus arm. No labels or reference boxes. Export anonymous boxes to J13."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
import threading

import j09_adaptive as policy
import j09_power
from j13_flow import check, digest, index, stamp, Tracker


def emit(results, videos, output):
    """Associate either source with the same IoU code. Scores are unavailable after LK."""
    frames = boxes = empty = 0
    with output.open('xb') as f:
        for key, meta in sorted(videos.items()):
            tracker = Tracker()
            for i in range(meta['frames']):
                reason, observations = results[key, i]
                ds = [[j, c, None, *box] for j, (c, box) in enumerate(observations)]
                tracks = tracker.step(i, ds)
                row = dict(session=key, generation=1, frame_id=i, t_ns=stamp(meta, i),
                           size=[320, 192], hands=[], tracks=tracks,
                           source='lk' if reason == 'track' else 'yolo')
                f.write((json.dumps(row, allow_nan=False)+'\n').encode())
                frames += 1
                boxes += len(tracks)
                empty += not tracks
    check(len(results) == frames, 'extra outputs')
    return dict(frames=frames, boxes=boxes, empty_frames=empty, tracks_sha256=digest(output))


def run(a):
    import cv2
    from edgevision_agent.diag_policy import plan
    from j01_ptq_eval import predict
    raw = a.mapping.read_bytes()
    videos, samples = index(json.loads(raw))
    clips = {k: (a.clips/(k+'.mp4'), v['frames']) for k, v in sorted(videos.items())}
    for k, (p, _) in clips.items():
        check(digest(p) == k, 'source')
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out/'mapping.json').write_bytes(raw)
    cv2.setNumThreads(1)
    with predict(a.engine) as infer, ThreadPoolExecutor(max_workers=1) as pool:
        policy.trial(clips, infer, None, warmup=True)
        paths = j09_power.rails(Path('/sys/class/hwmon'))
        stop = threading.Event()
        monitor = pool.submit(sample_rail, paths, stop)
        try:
            time.sleep(.12)
            t0 = time.monotonic_ns()
            outputs, timing = policy.trial(clips, infer, plan if a.mode == 'adaptive' else None)
            end = time.monotonic_ns()
            time.sleep(.15)
        finally:
            stop.set()
        data = [[t-t0, v, i] for t,v,i in monitor.result()]
        energy = j09_power.integrate(data, end-t0, None)
    report = emit(outputs, videos, a.out/'tracks.jsonl')
    check(report['frames'] == timing['frames'], 'count')
    report.update(videos=len(videos), tasks=len(samples), mode=a.mode, timing=timing,
                  mapping_sha256=digest(a.mapping), engine_sha256=digest(a.engine),
                  code_sha256=digest(Path(__file__)), policy_sha256=digest(Path(policy.__file__)))
    (a.out/'power.json').write_text(json.dumps(energy), encoding='utf8')
    report.update(power_sha256=digest(a.out/'power.json'), joules=energy['joules'], mean_w=energy['mean_w'])
    (a.out/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(timing, energy['joules'], flush=True)


def sample_rail(paths, stop):
    data = []
    while not stop.is_set():
        start = time.monotonic_ns()
        mv, ma = (int(path.read_bytes()) for path in paths)
        data.append([(start+time.monotonic_ns())//2, mv, ma])
        stop.wait(.1)
    return data


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=['full','adaptive'], required=True)
    for arg in ('mapping','clips','engine','out'):
        ap.add_argument('--'+arg, type=Path, required=True)
    run(ap.parse_args())
