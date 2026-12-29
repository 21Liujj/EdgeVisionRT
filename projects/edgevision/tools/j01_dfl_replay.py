"""DFL ablation. Repeat the same 77 unlabelled DROID terminal frames on Jetson."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import threading
import time

from j04_union_bench import energy_trace
from j09_object_score import check, decode, digest, integer
from j09_power import integrate, rails

INPUT = '15712606d57c69c0fb1bbc5c395b9daea49d62c1fa40322f397df229c2f07db6'
BASE = '4857636173fda1c789c9406d9e67ab1960e795c44d5164ddf12f2c799ba211c5'
ORDER = ('mixed', 'dfl', 'dfl', 'mixed')
COUNT = 77
REPEATS = 12


def compare(rows):
    out = {}
    check(len(rows) == COUNT and len({r['id'] for r in rows}) == COUNT, 'wrong frame set')
    for label in ('cup', 'bottle'):
        flags = []
        moved = changed = winners = 0
        for row in rows:
            a, b = row['mixed'], row['dfl']
            x, y = (v[label+'_peak'] for v in (a, b))
            for p in (x, y):
                check(0 <= p['score'] <= 1 and 0 <= integer(p['winner']) < 80
                      and len(p['xywh']) == 4 and all(math.isfinite(n) for n in p['xywh']), 'invalid peak')
            flags.append((integer(a[label]) > 0, integer(b[label]) > 0))
            moved += x['xywh'] != y['xywh']
            changed += x['score'] != y['score']
            winners += x['winner'] != y['winner']
        out[label] = dict(both=flags.count((True, True)), neither=flags.count((False, False)),
                          lost=flags.count((True, False)), added=flags.count((False, True)),
                          changed_xywh=moved, changed_peak=changed, changed_winner=winners)
    return out


def timing(trials):
    check(tuple(t['arm'] for t in trials) == ORDER, 'ABBA order')
    results = {}
    for arm in ORDER[:2]:
        group = [t for t in trials if t['arm'] == arm]
        check(len({digest(t['output']) for t in group}) == 1, 'last output differs')
        for t in group:
            n = COUNT*REPEATS
            ns = t['times_ns']
            elapsed = integer(t['elapsed_ns'])
            check(len(ns) == n and all(integer(x) > 0 for x in ns) and sum(ns) <= elapsed, 'durations')
            check(len(t['power']) > 2, 'short power trace')
            joules = integrate(t['power'], elapsed, n)['joules']
            check(abs(joules-t['joules']) < 1e-6, 'energy')
        results[arm] = dict(
            calls=2*n, joules_per_call=sum(t['joules'] for t in group)/(2*n),
            mean_cpu_ms=sum(integer(t['cpu_ns']) for t in group)/(2*n*1e6),
            **{'p%d_ms' % p: [sorted(t['times_ns'])[math.ceil(p*n/100)-1]/1e6 for t in group]
               for p in (50, 95, 99)})
    return results


def measure(arm, infer, images, paths):
    for im in images[:10]:
        infer(im)
    power, times = [], []
    stop = threading.Event()
    reader = threading.Thread(target=energy_trace, args=(paths, stop, power), daemon=True)
    reader.start()
    try:
        time.sleep(.12)
        check(power and reader.is_alive(), 'no telemetry')
        cpu = time.process_time_ns()
        start = time.monotonic_ns()
        for _ in range(REPEATS):
            for im in images:
                before = time.monotonic_ns()
                output = infer(im)
                times.append(time.monotonic_ns()-before)
        elapsed = time.monotonic_ns()-start
        cpu = time.process_time_ns()-cpu
    finally:
        stop.set()
        reader.join(timeout=2)
    check(not reader.is_alive(), 'sampler stuck')
    trace = [[ns-start, mv, ma] for ns, mv, ma in power]
    joules = integrate(trace, elapsed, len(times))['joules']
    return dict(arm=arm, elapsed_ns=elapsed, cpu_ns=cpu, times_ns=times, power=trace, joules=joules,
                output=sha256(output.tobytes()).hexdigest())


def run(frames, mixed, dfl, old):
    import cv2
    import numpy as np
    from j01_ptq_eval import predict
    from j01_robot_agreement import detect
    from yolo_reference import letterbox
    files = sorted(frames.glob('*.jpg'))
    check(len(files) == COUNT and sha256('\n'.join(f.stem for f in files).encode()).hexdigest() == INPUT,
          'wrong input set')
    check(sha256(mixed.read_bytes()).hexdigest() == BASE, 'wrong mixed engine')
    history = decode(old.read_bytes())
    check(history['candidate'] == BASE and history['input_set'] == INPUT and
          len(history['rows']) == COUNT, 'wrong history')
    a, b = detect(mixed, files), detect(dfl, files)
    rows, images = [], []
    for f, before, after, archived in zip(files, a, b, history['rows']):
        check(f.stem[:16] == archived['jpeg_digest16'] and before == archived['candidate'], 'baseline drift')
        rows.append(dict(id=f.stem[:16], mixed=before, dfl=after))
        buf = f.read_bytes()
        check(sha256(buf).hexdigest() == f.stem, 'frame changed')
        im = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
        chw, _ = letterbox(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        images.append(chw[None].astype(np.float32)/np.float32(255))
    paths = rails(Path('/sys/class/hwmon'))
    trials = []
    for arm in ORDER:
        with predict(mixed if arm == 'mixed' else dfl) as infer:
            trials.append(measure(arm, infer, images, paths))
    return dict(input_set=INPUT, mixed=BASE, dfl=sha256(dfl.read_bytes()).hexdigest(), rows=rows,
                agreement=compare(rows), trials=trials, timing=timing(trials))


def verify(data):
    check(data['input_set'] == INPUT and data['mixed'] == BASE and digest(data['dfl']) != BASE, 'models')
    check(data['agreement'] == compare(data['rows']) and data['timing'] == timing(data['trials']), 'summary')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('frames', 'mixed', 'dfl', 'old', 'out', 'verify'):
        cli.add_argument('--'+arg, type=Path)
    args = cli.parse_args()
    values = (args.frames, args.mixed, args.dfl, args.old, args.out)
    if args.verify and not any(values):
        data = decode(args.verify.read_bytes())
        verify(data)
    elif not args.verify and all(values):
        data = run(*values[:-1])
        verify(data)
        with args.out.open('x') as fp:
            json.dump(data, fp, separators=(',', ':'), allow_nan=False)
            fp.write('\n')
    else:
        cli.error('use --frames DIR --mixed ENGINE --dfl ENGINE --old JSON --out NEW or --verify JSON')
    print(data['agreement'], data['timing'])
