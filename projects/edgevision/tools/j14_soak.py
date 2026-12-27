"""Sustained replay check for cached J05 perception. No GPU or device acquisition."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time


def quantile(values, pct):
    return sorted(values)[math.ceil(len(values) * pct / 100) - 1]


def replay_once(cache, previous, fusion):
    """Run from a new tracker state. Include rejections and both event geometries in the digest."""
    first = last = None
    frames = accepted = events = rejects = 0
    digest = hashlib.sha256()
    latencies = []
    gap = 0
    with cache.open('rb') as src:
        for line in src:
            row = json.loads(line)
            t = time.monotonic_ns()
            item, changes, bad = fusion.step(row)
            done = time.monotonic_ns()
            if first is None:
                first = done
            if previous is not None:
                gap = max(gap, done - previous)
            last = previous = done
            latencies.append((done - t) / 1e6)
            digest.update(json.dumps([item, changes, bad], sort_keys=True, allow_nan=False,
                                     separators=(',', ':')).encode() + b'\n')
            frames += 1
            accepted += int(item is not None)
            events += len(changes)
            rejects += len(bad)
    if not frames or accepted != frames:
        raise ValueError('expected a nonempty, fully accepted source clip')
    return dict(frames=frames, accepted=accepted, events=events, diagnostics=rejects,
                sha256=digest.hexdigest(), first_ns=first, completed_mono_ns=last,
                fusion_p95_ms=quantile(latencies, 95), max_gap_ms=gap/1e6)


def run(cache, seconds, out):
    from j05_pipeline import Fusion
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = dict(scope='J05_CPU_CACHE_REPLAY', gpu=False, live=False,
                  start_unix_ns=time.time_ns(), target_s=seconds, status='FAIL',
                  loops=0, processed=0, max_gap_ms=0, source=str(cache))
    previous = None
    try:
        with (out / 'windows.jsonl').open('x') as log:
            while time.monotonic() - start < seconds or report['loops'] == 0:
                row = replay_once(cache, previous, Fusion())
                previous = row['completed_mono_ns']
                row['loop'] = report['loops'] + 1
                row['elapsed_s'] = time.monotonic() - start
                log.write(json.dumps(row) + '\n')
                log.flush()
                if report.setdefault('reference_sha256', row['sha256']) != row['sha256']:
                    raise ValueError('output changed across replays')
                report['loops'] += 1
                report['processed'] += row['frames']
                report['max_gap_ms'] = max(report['max_gap_ms'], row['max_gap_ms'])
        if report['loops'] < 2:
            raise ValueError('need at least two passes for a repeatability claim')
        report['status'] = 'REPLAY_MATCH'
    finally:
        report['elapsed_s'] = time.monotonic() - start
        report['end_unix_ns'] = time.time_ns()
        with (out / 'summary.json').open('x') as fp:
            json.dump(report, fp, indent=2)
    print(json.dumps(report))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--cache', type=Path, required=True)
    cli.add_argument('--seconds', type=int, required=True)
    cli.add_argument('--out', type=Path, required=True)
    a = cli.parse_args()
    if a.seconds <= 0:
        cli.error('duration must be positive')
    run(a.cache, a.seconds, a.out)
