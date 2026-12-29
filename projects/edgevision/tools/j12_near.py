"""Per-frame near-field hints on J09 registered metric depth. No free-space claim."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
from time import perf_counter_ns as now, process_time_ns

import numpy as np

from j12_rgbd import COUNT, REDWOOD_PAIRS, TUM_PAIRS


ROWS, COLS = 12, 16
UNKNOWN, NO_HINT, NEAR = -1, 0, 1
SETS = {'tum': (COUNT, TUM_PAIRS), 'redwood': (5, REDWOOD_PAIRS)}
# Hash of the independently sorted uint16 grid digest and per-frame summaries.
EXPECTED = {'tum': 'a2dddbff00f507d99fa591d159e93887fb33f9cd575fd3e9cfc67b8aad5f0754',
            'redwood': 'afe50b0c7ad4681e70cda997d896b5b59efabfeb9f74cddede185b9b715c3163'}
ORDER = ('loop', 'batch', 'batch', 'loop') * 4


def loop(z, height, width):
    valid = np.empty((ROWS, COLS), dtype=np.int32)
    near = np.empty_like(valid)
    for y in range(ROWS):
        for x in range(COLS):
            cell = z[y*height:(y+1)*height, x*width:(x+1)*width]
            valid[y, x] = np.count_nonzero(cell > 0)
            near[y, x] = int(valid[y, x]) - np.count_nonzero(cell > 1)
    return valid, near


def batch(z, height, width):
    def totals(mask):
        cells = mask.reshape(ROWS, height, COLS, width)
        return cells.sum(axis=1, dtype=np.int32).sum(axis=2, dtype=np.int32)
    valid = totals(z > 0)
    # Z is finite and nonnegative. Subtracting far counts excludes missing zeros.
    return valid, valid - totals(z > 1)


class NearGrid:
    """One instance per stream. Call step(i, row) on the 'depth' publish callback."""
    def __init__(self, mode='batch'):
        self.count = {'loop': loop, 'batch': batch}[mode]
        self.last = -1

    def step(self, frame_id, row):
        def reject(reason):
            return dict(frame_id=frame_id, valid=False, reason=reason, grid=None)

        if type(frame_id) is not int or frame_id <= self.last:
            return reject('STALE_FRAME')
        self.last = frame_id
        if not isinstance(row, dict) or type(row.get('frame_id')) is not int or row['frame_id'] != frame_id:
            return reject('FRAME_MISMATCH')
        if row.get('valid') is not True:
            return reject(row.get('reason', 'INVALID_DEPTH'))
        z = row.get('map_m')
        if (not isinstance(z, np.ndarray) or z.ndim != 2 or not z.size or z.dtype != '<f4'
                or not z.flags.c_contiguous or z.flags.writeable
                or row.get('pairing') not in ('timestamp', 'manifest')):
            return reject('BAD_METRIC_MAP')
        h, w = z.shape
        if h % ROWS or w % COLS or z.size > np.iinfo(np.int32).max:
            return reject('UNSUPPORTED_LAYOUT')
        if not (z.min() >= 0 and np.isfinite(z.max())):
            return reject('BAD_DEPTH')
        valid, near = self.count(z, h//ROWS, w//COLS)
        if type(row.get('valid_pixels')) is not int or row['valid_pixels'] != valid.sum():
            return reject('PIXEL_MISMATCH')
        area = (h//ROWS)*(w//COLS)
        grid = np.where(2*valid < area, UNKNOWN, 10*near >= valid).astype(np.int8)
        if (grid == UNKNOWN).all():
            return reject('LOW_COVERAGE')
        grid.flags.writeable = False
        return dict(frame_id=frame_id, valid=True, reason='OK', grid=grid)


def reference(raw, scale):
    """Separate integer check. Sort valid source pixels and query nearest-rank P10."""
    grid = np.full((ROWS, COLS), UNKNOWN, dtype=np.int8)
    for y, strip in enumerate(np.split(raw, ROWS)):
        for x, cell in enumerate(np.split(strip, COLS, axis=1)):
            samples = np.sort(cell[(cell != 0) & (cell != 65535)])
            if samples.size * 2 >= cell.size:
                grid[y, x] = int(samples[(samples.size-1)//10] <= scale)
    return grid


def check(ok, why):
    if not ok:
        raise ValueError(why)


def replay(root, name):
    from j09_board import Board, Scheduler
    from j12_replay import inputs, run

    source = run(root)
    check(source['sample_sha256'] == SETS[name][1], 'wrong dataset')
    runner = Board('object_depth', detect=lambda _: ())
    plan = Scheduler(runner.periods, 'burst', 30, dict.fromkeys(runner.periods, 0))
    rows, expected, frames = [], [], []
    adapter = NearGrid()

    def publish(i, task, row):
        if task == 'depth':
            rows.append(row)
            result = adapter.step(i, row)
            check(result['valid'] and np.array_equal(result['grid'], expected[i]), 'callback mismatch')

    for bgr, pair in inputs(root, source):
        i = pair.frame_id
        grid = reference(pair.raw, pair.units_per_m)
        expected.append(grid)
        runner.step(plan, bgr, i, now(), pair, publish)
        center = rows[i]['center']
        # 640x480 center ROI is [240,400) x [180,300). Exclude all touching cells.
        outside = (grid == NEAR)
        outside[4:8, 6:10] = False
        frames.append(dict(near=int((grid == NEAR).sum()), unknown=int((grid == UNKNOWN).sum()),
                           outside=int(outside.sum()), center=(
                               int(center['near_m'] <= 1) if center['valid'] else UNKNOWN)))

    for mode in ('loop', 'batch'):
        for _ in range(3):
            NearGrid(mode).step(0, rows[0])
    trials = []
    for mode in ORDER:
        consumer = NearGrid(mode)
        outputs, durations = [], []
        start = process_time_ns()
        for i, row in enumerate(rows):
            begin = now()
            result = consumer.step(i, row)
            durations.append(now()-begin)
            outputs.append(result['grid'])
        cpu = process_time_ns()-start
        check(np.array_equal(np.stack(outputs), np.stack(expected)), 'per-cell mismatch')
        trials.append(dict(mode=mode, wall_ns=durations, cpu_ns=cpu))
    return dict(source=source['sample_sha256'], frames=frames, trials=trials,
                grid_sha256=hashlib.sha256(np.stack(expected)).hexdigest())


def summarize(data):
    check(set(data) == set(SETS), 'dataset coverage')
    result = {}
    for name, (n, pin) in SETS.items():
        d = data[name]
        check(d['source'] == pin and len(d['frames']) == n, 'sample coverage')
        signature = json.dumps([d['grid_sha256'], d['frames']], sort_keys=True).encode()
        check(hashlib.sha256(signature).hexdigest() == EXPECTED[name], 'reference output changed')
        for f in d['frames']:
            check(set(f) == {'near', 'unknown', 'outside', 'center'}
                  and all(type(v) is int for v in f.values()) and f['center'] in (-1, 0, 1)
                  and 0 <= f['outside'] <= f['near'] <= ROWS*COLS-f['unknown'] <= ROWS*COLS
                  and f['near']-f['outside'] <= 16, 'grid counts')
        stats = result[name] = dict(frames=n, cells=n*ROWS*COLS,
                                    near=sum(f['near'] for f in d['frames']),
                                    unknown=sum(f['unknown'] for f in d['frames']),
                                    center_no_hint=sum(f['center'] == NO_HINT for f in d['frames']),
                                    outside_when_center_negative=sum(
                                        f['center'] == NO_HINT and f['outside'] > 0 for f in d['frames']))
        trials = d['trials']
        check(tuple(t['mode'] for t in trials) == ORDER, 'trial order')
        for t in trials:
            check(len(t['wall_ns']) == n and all(type(v) is int and v > 0 for v in t['wall_ns'])
                  and type(t['cpu_ns']) is int and t['cpu_ns'] >= 0, 'duration')
        for mode in ('loop', 'batch'):
            group = [t for t in trials if t['mode'] == mode]
            times = sorted(v for t in group for v in t['wall_ns'])
            stats[mode] = dict(calls=len(times), p50_ns=times[(len(times)-1)//2],
                               p95_ns=times[math.ceil(.95*len(times))-1],
                               cpu_ns=sum(t['cpu_ns'] for t in group))
    return result


def verify(report):
    summary = summarize(report['data'])
    check(json.dumps(report['summary'], sort_keys=True) == json.dumps(summary, sort_keys=True),
          'summary mismatch')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--rgbd', type=Path, help='Parent of prepared tum and redwood directories')
    group.add_argument('--verify', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.rgbd and args.out:
        import cv2
        cv2.setNumThreads(1)
        data = {name: replay(args.rgbd/name, name) for name in SETS}
        filenames = ('j12_near.py', 'j12_rgbd.py', 'j12_map.py', 'j12_replay.py', 'j09_board.py')
        sources = {s: hashlib.sha256(Path(__file__).with_name(s).read_bytes()).hexdigest()
                   for s in filenames}
        report = dict(data=data, summary=summarize(data), sources=sources,
                      runtime=dict(system=platform.system(), machine=platform.machine(),
                                   python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__))
        with args.out.open('x', encoding='utf8', newline='\n') as f:
            json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
            f.write('\n')
    elif args.verify and not args.out:
        from j09_object_score import decode
        report = decode(args.verify.read_bytes())
    else:
        parser.error('use --rgbd DIR --out NEW.json or --verify REPORT.json')
    print(json.dumps(verify(report), sort_keys=True))
