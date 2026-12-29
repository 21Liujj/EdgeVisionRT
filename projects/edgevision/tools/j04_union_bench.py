"""Measure eager vs conditional center inference for the frozen union10 proposal only."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import threading
import time

from j04_bottle import fingerprint, manifest, propose, replay
from j04_continuity import PIN
from j04_robot_score import read
from j09_object_score import check
from j09_power import integrate, rails

ORDER = ('eager', 'conditional', 'conditional', 'eager')


def union(boxes, infer_center, conditional):
    """Do not request a crop when a full-frame bottle already decides union10."""
    if conditional:
        strong, extra, _ = propose(boxes, (), ())
        if any(b[0] == 39 for b in strong) or extra['weak10'] is not None:
            return strong, extra['weak10'], False
    strong, extra, _ = propose(boxes, (), infer_center())
    return strong, extra['union10'], True


def energy_trace(paths, stop, samples):
    while True:
        last = stop.is_set()
        before = time.monotonic_ns()
        mv, ma = [int(p.read_bytes()) for p in paths]
        samples.append([(before+time.monotonic_ns())//2, mv, ma])
        if last:
            return
        stop.wait(.1)


def digest(row):
    return sha256(json.dumps(row, allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def summarize(trials):
    check(tuple(t['mode'] for t in trials) == ORDER, 'ABBA order')
    check(len({t['union_sha256'] for t in trials}) == 1, 'union changed')
    result = {}
    for mode in ORDER[:2]:
        rows = [t for t in trials if t['mode'] == mode]
        for t in rows:
            check(t['frames'] == 3069 and t['clips'] == 14 and t['proposals'] == 1958
                  and t['calls'] == (3069 if mode == 'eager' else 1288), 'denominators')
            check(sum(n for n,c in t['by_clip']) == 3069 and sum(c for n,c in t['by_clip']) == t['calls']
                  and len(t['by_clip']) == 14 and all(0 <= c <= n for n,c in t['by_clip']), 'per clip')
            check(t['elapsed_ns'] > 0 and 0 < t['p50_ns'] <= t['p95_ns'] <= t['p99_ns'], 'latency')
            energy = integrate(t['power'], t['elapsed_ns'], 0)
            check(abs(t['joules']-energy['joules']) < 1e-5, 'energy mismatch')
        result[mode] = dict(calls=rows[0]['calls'], frames=3069,
                            mean_s=sum(t['elapsed_ns'] for t in rows)/2e9,
                            mean_j=sum(t['joules'] for t in rows)/2,
                            mean_cpu_s=sum(t['cpu_ns'] for t in rows)/2e9,
                            p95_ms=[t['p95_ns']/1e6 for t in rows])
    return result


def measured(mode, clips, full, reference, infer, paths):
    import cv2
    from j04_center import top_bottle, probe
    power, times, by_clip, output = [], [], [], []
    stop = threading.Event()
    sampler = threading.Thread(target=energy_trace, args=(paths, stop, power), daemon=True)
    sampler.start()
    try:
        time.sleep(.12)
        check(power and sampler.is_alive(), 'no power telemetry')
        cpu = time.process_time_ns()
        start = time.monotonic_ns()
        for i, path in enumerate(clips):
            cap = cv2.VideoCapture(str(path))
            calls = n = 0
            try:
                while True:
                    ok, im = cap.read()
                    if not ok:
                        break
                    row = full[i, n]
                    check(sha256(im).hexdigest() == row['bgr'], 'different decoded frame')
                    def crop():
                        x, meta = probe.prepare('rtm', im[:, 70:250])
                        return top_bottle(infer(x), meta)
                    begin = time.monotonic_ns()
                    strong, proposal, ran = union(row['boxes'], crop, mode == 'conditional')
                    times.append(time.monotonic_ns()-begin)
                    calls += int(ran)
                    output.append([path.stem, n, strong, proposal])
                    n += 1
                check(n > 0 and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == n, 'truncated video')
            finally:
                cap.release()
            by_clip.append([n, calls])
        elapsed, cpu_ns = time.monotonic_ns()-start, time.process_time_ns()-cpu
    finally:
        stop.set()
        sampler.join(timeout=2)
    check(not sampler.is_alive(), 'power thread did not finish')
    samples = [[ns-start, mv, ma] for ns,mv,ma in power]
    energy = integrate(samples, elapsed, 0)
    times.sort()
    sig = digest(output)
    check(sig == reference, 'strong or union10 differs from frozen output')
    return dict(mode=mode, frames=len(output), clips=len(clips), by_clip=by_clip,
                calls=sum(c for n,c in by_clip), proposals=sum(x[-1] is not None for x in output),
                elapsed_ns=elapsed, cpu_ns=cpu_ns, power=samples, joules=energy['joules'],
                union_sha256=sig, **{f'p{p}_ns':times[math.ceil(len(times)*p/100)-1] for p in (50,95,99)})


def run(root, dirs, model, out):
    import cv2
    from j04_center import probe, top_bottle
    sources = {}
    for name in ('__main__', 'j04_center', 'j04_robot_probe', 'j04_continuity', 'j04_robot_score',
                 'j04_bottle', 'j09_power', 'j09_object_score'):
        path = Path(__file__ if name == '__main__' else sys.modules[name].__file__)
        sources[path.name] = sha256(path.read_bytes()).hexdigest()
    cv2.setNumThreads(1)
    out.mkdir(exist_ok=False)
    lookup = manifest(root/'rtm')
    paths = sorted([p for d in dirs for p in d.glob('*.mp4')], key=lambda p:p.stem)
    check([p.stem for p in paths] == sorted(lookup) and len(paths) == 14 and
          all(probe.yolo.sha(p) == p.stem for p in paths), 'video set')
    frozen, meta, _ = replay(root/'rtm', root/'center', lookup)
    check(probe.yolo.sha(model) == meta['model'] == PIN['engine'] and meta['sha256'] == PIN['rtm']
          and fingerprint(frozen, lookup)['digest'] == PIN['proposals'], 'wrong reference')
    ref = digest([[paths[i].stem, n, v['strong'], v['extra']['union10']]
                  for (i,n),v in sorted(frozen.items())])
    del frozen
    episodes = {lookup[k]:dict(width=320, height=180, frames=n) for k,n in meta['videos'].items()}
    _, full = read(root/'rtm', 'rtm', lookup, episodes)
    rail = rails(Path('/sys/class/hwmon'))
    info, trials = {}, []
    with probe.predictor('rtm', model, out, info) as infer:
        cap = cv2.VideoCapture(str(paths[0]))
        try:
            for _ in range(10):
                ok, im = cap.read()
                check(ok, 'warmup')
                x, mapping = probe.prepare('rtm', im[:,70:250])
                top_bottle(infer(x), mapping)
        finally:
            cap.release()
        for i, mode in enumerate(ORDER):
            t = measured(mode, paths, full, ref, infer, rail)
            trials.append(t)
            with (out/f'trial-{i}.json').open('x') as stream:
                json.dump(t, stream, allow_nan=False)
            print(mode, t['calls'], t['elapsed_ns'], t['joules'], flush=True)
    report = dict(pins=PIN, sources=sources, runtime=info, reference=ref,
                  trials=trials, summary=summarize(trials))
    with (out/'report.json').open('x') as stream:
        json.dump(report, stream, allow_nan=False)
        stream.write('\n')


# J04 VERIFY BEGIN
def verify_consistency(data):
    """Check archived counts and feasible durations. Individual times were not saved."""
    # In digest order from j04-continuity.json: frames, frames - strong_frames - weak10.
    expected = [(278, 188), (155, 0), (242, 29), (387, 0), (312, 94), (232, 232), (104, 85),
                (145, 41), (86, 0), (157, 0), (304, 218), (242, 185), (156, 129), (269, 87)]
    check(data['reference'] == '96f81ae40d3104d1057eefa4ea8230e94a10975e369848ea1573dfda0f5b83e9',
          'unexpected frozen union')
    check(data['runtime']['backend'] == 'TensorRT', 'wrong backend')
    seen = set()
    for t in data['trials']:
        for key in ('frames', 'clips', 'calls', 'proposals', 'elapsed_ns', 'cpu_ns',
                    'p50_ns', 'p95_ns', 'p99_ns'):
            check(type(t[key]) is int and t[key] > 0, 'invalid '+key)
        check(all(type(x) is int for pair in t['by_clip'] for x in pair)
              and t['by_clip'] == [[n, n if t['mode'] == 'eager' else c] for n, c in expected],
              'unexpected clip coverage')
        # Sorted non-overlapping intervals at or above each nearest-rank boundary.
        # The first k50-1 durations may be zero. CPU time may sum several threads.
        n = t['frames']
        k50, k95, k99 = [(n*p+99)//100 for p in (50, 95, 99)]
        minimum = ((k95-k50)*t['p50_ns'] + (k99-k95)*t['p95_ns']
                   + (n-k99+1)*t['p99_ns'])
        check(minimum <= t['elapsed_ns'], 'latency exceeds elapsed window')
        check(len(t['power']) >= 2 and all(type(v) is int for row in t['power'] for v in row),
              'expected integer ns, mV, mA')
        fingerprint = digest(t['power'])
        check(fingerprint not in seen, 'reused power window')
        seen.add(fingerprint)


# J04 VERIFY END
if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path)
    cli.add_argument('--clips', type=Path, nargs='+')
    cli.add_argument('--model', type=Path)
    cli.add_argument('--out', type=Path)
    cli.add_argument('--verify', type=Path)
    a = cli.parse_args()
    if a.verify:
        data = json.loads(a.verify.read_bytes())
        # J04 VERIFY BEGIN
        verify_consistency(data)
        # J04 VERIFY END
        check(data['pins'] == PIN and all(t['union_sha256'] == data['reference'] for t in data['trials']),
              'changed reference')
        check(data['summary'] == summarize(data['trials']), 'summary mismatch')
        print(data['summary'])
    elif a.root and a.clips and a.model and a.out:
        run(a.root, a.clips, a.model, a.out)
    else:
        cli.error('use --root DIR --clips DIR... --model ENGINE --out NEW or --verify REPORT')
