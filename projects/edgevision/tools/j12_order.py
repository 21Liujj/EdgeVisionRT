"""Relative inverse depth comparison and clocked RGB inference. No monocular metres."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from j09_board import board, Scheduler, now
from j12_mono import Relative, load, MODEL, ONNX_SHA
from j12_rgbd import run, digest
from j12_replay import inputs


def check(ok, message):
    if not ok:
        raise ValueError(message)


def available_kib():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1])
    raise ValueError('MISSING_MEMINFO')


def p95(values):
    return round(sorted(values)[math.ceil(len(values)*.95)-1], 4)


def score(raw, scale, inv):
    """Fixed 16 x 12 pixel centres for 640x480. Ignore Z gaps below 10 cm."""
    check(raw.shape == inv.shape == (480, 640), 'SHAPE')
    z = raw[20::40, 20::40].ravel().astype(np.int64)
    pred = inv[20::40, 20::40].ravel()
    a, b = np.triu_indices(len(z), 1)
    valid = (z > 0) & (z < 65535)
    use = valid[a] & valid[b] & (np.abs(z[a]-z[b])*10 >= scale)
    a, b = a[use], b[use]
    # Higher inverse-depth values must correspond to lower measured camera Z.
    right = ((z[a] < z[b]) & (pred[a] > pred[b])) | ((z[a] > z[b]) & (pred[a] < pred[b]))
    return dict(pairs=len(a), correct=int(right.sum()), ties=int((pred[a] == pred[b]).sum()))


def summary(rows):
    count = sum(s['pairs'] for s in rows)
    right = sum(s['correct'] for s in rows)
    check(count > 0, 'EMPTY')
    return dict(frames=len(rows), pairs=count, correct=right, accuracy_pct=round(100*right/count, 4),
                p95_ms=p95([s['service_ms'] for s in rows]),
                mean_ms=round(sum(s['service_ms'] for s in rows)/len(rows), 4))


def measure(model, data):
    for _ in range(3):
        check(model.step(data[0][0], 0)['valid'], 'WARMUP')
    rows = []
    for im, pair in data:
        start = now()
        result = model.step(im, pair.frame_id)
        elapsed = now()-start
        check(result['valid'], 'PREDICTION')
        inv = result['relative_inv']
        rows.append(dict(frame=pair.frame_id, service_ms=elapsed/1e6,
                         map_sha256=hashlib.sha256(inv).hexdigest(),
                         **score(pair.raw, pair.units_per_m, inv)))
    return dict(summary=summary(rows), rows=rows)


def clip_trial(args, data, period):
    # Same primary work on every image. Relative maps are separate periodic outputs.
    with board('object_depth', args.engine, args.lib, {}, args.relative, period) as runner:
        samples = {k:[] for k in runner.periods}
        for i, im in enumerate(data[:5]):
            results = {}
            for name in runner.periods:
                start = now()
                results[name] = runner.run_task(name, im, i, None, results)
                samples[name].append(now()-start)
        runner.reset()
        costs = {k:sorted(v)[2] for k, v in samples.items()}
        sched = Scheduler(runner.periods, 'spread', 30, costs)
        latest = {}

        def publish(i, name, row):
            latest[name] = (i, row)

        trace, primary, relative, samples = [], [], [], []
        origin = now()
        for i, im in enumerate(data):
            wait = origin+sched.tick(i)-now()
            if wait > 0:
                time.sleep(wait/1e9)
            results, stamps = runner.step(sched, im, i, origin, publish=publish)
            check(latest['detect'][0] == i and latest['depth'][1]['reason']=='NO_SENSOR', 'STALE')
            primary.append(latest['detect'][1])
            if 'relative' in results:
                sid, r = latest['relative']
                check(sid == i == r['frame_id'] and r['valid'], 'RELATIVE')
                relative.append(i)
            trace.extend(stamps)
            if not i % 6:
                samples.append(available_kib())
        check(not sched.pending and len(relative)*period == len(data), 'ACCOUNTING')
        return dict(period=period, frames=len(data), relative_frames=relative, available_kib=samples,
                    detections_sha256=hashlib.sha256(json.dumps(primary, allow_nan=False).encode()).hexdigest(),
                    trace=trace, stats=clock_stats(trace, len(data), period))


def clock_stats(trace, n, period):
    periods = dict(detect=1, depth=1, relative=period)
    seen = {(name, rel) for name, p in periods.items() for rel in range(0, n, p)}
    last = 0
    tick = lambda i: i*1000000000//30
    for name, rel, i, start, end, deadline, count in trace:
        check((name, rel) in seen, 'REQUEST')
        seen.remove((name, rel))
        check(rel <= i < rel+periods[name] and max(last, tick(i)) <= start < end
              and deadline == tick(rel+periods[name]), 'TIME')
        last = end
        if name in ('depth', 'relative'):
            check(count == int(name=='relative'), 'SOURCE')
    check(not seen, 'DROPPED')
    out = {}
    for task in ('detect', 'relative'):
        rows = [r for r in trace if r[0]==task]
        span = max(tick(n), last)
        out[task] = dict(requested=len(rows), on_time=sum(r[4]<=r[5] for r in rows),
                         within_33ms=sum(r[4] <= tick(r[1]+1) for r in rows),
                         updates_hz=round(len(rows)*1e9/span, 3),
                         max_interval_ms=round(max(((b[4]-a[4])/1e6 for a, b in zip(rows, rows[1:])),
                                                   default=0), 4),
                         service_p95_ms=p95([(r[4]-r[3])/1e6 for r in rows]),
                         response_p95_ms=p95([(r[4]-tick(r[1]))/1e6 for r in rows]))
    return out


def verify(o):
    check(o['model_sha256']==ONNX_SHA, 'SOURCE')
    for name, size in (('tum',30), ('redwood',5)):
        for policy in ('cpu', 'trt'):
            part = o[name][policy]
            check([r['frame'] for r in part['rows']]==list(range(size)), 'COVERAGE')
            check(all(0 <= r['correct'] <= r['pairs'] <= 18336 and r['service_ms'] > 0
                      for r in part['rows']), 'SCORES')
            check(summary(part['rows'])==part['summary'], 'SUMMARY')
            print(name, policy, part['summary'])
    trials = o['trials']
    check([r['period'] for r in trials]==[1,6,6,1], 'ORDER')
    check(len({r['detections_sha256'] for r in trials})==1, 'PRIMARY_MISMATCH')
    for trial in trials:
        check(trial['frames']==120 and trial['relative_frames']==[
            r[2] for r in trial['trace'] if r[0]=='relative'], 'FRAME_IDS')
        check(trial['stats']==clock_stats(trial['trace'],120,trial['period']), 'CLOCK')
        print(trial['period'], trial['stats'])


def benchmark(args):
    import resource
    cv2.setNumThreads(1)
    result = dict(model=MODEL, model_sha256=digest(args.model), engine_sha256=digest(args.relative),
                  detection_sha256=digest(args.engine), lib_sha256=digest(args.lib),
                  rgb_sha256=digest(args.clip), opencv=cv2.__version__, numpy=np.__version__,
                  code={n:digest(Path(__file__).with_name(n+'.py')) for n in
                        ('j12_order','j12_mono','j09_board')},
                  note='MiDaS only sees RGB. Per-frame Z-order, not absolute range. '
                       'DROID predecoded to RAM, relative maps have no ground truth there.')
    for name in ('tum','redwood'):
        root = args.rgbd/name
        source = run(root)
        data = list(inputs(root, source))
        item = dict(sample_sha256=source['sample_sha256'])
        for policy, path in [('cpu',args.model),('trt',args.relative)]:
            item[policy] = measure(Relative(load(path)), data)
        result[name] = item
    frames = []
    cap = cv2.VideoCapture(str(args.clip))
    try:
        for _ in range(120):
            ok, bgr = cap.read()
            check(ok, 'SHORT_CLIP')
            frames.append(bgr)
    finally:
        cap.release()
    result['trials'] = [clip_trial(args, frames, p) for p in (1,6,6,1)]
    result['process_maxrss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    verify(result)
    with args.out.open('x') as f:
        f.write(json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    names = ('model', 'relative', 'rgbd', 'clip', 'engine', 'lib', 'out')
    for name in names+('verify',):
        parser.add_argument('--'+name, type=Path)
    args = parser.parse_args()
    if args.verify:
        verify(json.loads(args.verify.read_bytes()))
    elif all(getattr(args, opt) for opt in names):
        benchmark(args)
    else:
        parser.error('supply --verify REPORT or all replay arguments')
