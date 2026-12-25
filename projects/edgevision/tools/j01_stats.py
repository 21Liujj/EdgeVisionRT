#!/usr/bin/env python3
"""Independent recomputation of an edgevision_inference_probe run from raw records.

Latency is completed_mono_ns - host_dq_ns (same process, CLOCK_MONOTONIC): it
starts at DQBUF, not at exposure, and ends after GPU completion + NMS, not at
publication. Windows are fixed before the run: full = probe start to last
completion; steady = [first completion + warmup, first completion + seconds).
Exit status is non-zero on any integrity violation.
"""
import argparse
import csv
import json
import math
import pathlib
import re


def nearest_rank(values, p):
    if not values:
        return 'NA'
    ordered = sorted(values)
    return ordered[max(1, math.ceil(p * len(ordered))) - 1]


def window_stats(rows, start_ns, end_ns, deadline_ms):
    inside = [r for r in rows if start_ns <= r['completed_mono_ns'] < end_ns]
    latency = [(r['completed_mono_ns'] - r['host_dq_ns']) / 1e6 for r in inside]
    length = (end_ns - start_ns) / 1e9
    edges = [start_ns] + [r['completed_mono_ns'] for r in inside] + [end_ns]
    return {'start_ns': start_ns, 'end_ns': end_ns, 'length_s': round(length, 3), 'n': len(inside),
            'p50_ms': nearest_rank(latency, .50), 'p95_ms': nearest_rank(latency, .95),
            'p99_ms': nearest_rank(latency, .99), 'max_ms': max(latency) if latency else 'NA',
            'fps': len(inside) / length if length > 0 else 'NA',
            'longest_gap_ms': max(b - a for a, b in zip(edges, edges[1:])) / 1e6,
            'over_deadline': sum(v > deadline_ms for v in latency),
            'empty_results': sum(not r['detections'] for r in inside)}


def check_rows(rows):
    errors = []
    seen = set()
    last = {}
    previous_completion = None
    sequence_skips = 0
    for number, r in enumerate(rows, 1):
        key = (r['generation'], r['frame_id'])
        if key in seen:
            errors.append(f'row {number}: duplicate generation/frame_id {key}')
        seen.add(key)
        if r['completed_mono_ns'] < r['host_dq_ns']:
            errors.append(f'row {number}: negative duration')
        if previous_completion is not None and r['completed_mono_ns'] < previous_completion:
            errors.append(f'row {number}: completion time out of order')
        previous_completion = r['completed_mono_ns']
        if last:
            newest = max(last)
            if r['generation'] < newest:
                errors.append(f"row {number}: result from old generation {r['generation']} after {newest}")
        if r['generation'] in last:
            frame_id, sequence = last[r['generation']]
            if r['frame_id'] <= frame_id:
                errors.append(f'row {number}: frame_id not increasing')
            if r['sequence'] > sequence:
                sequence_skips += r['sequence'] - sequence - 1
            else:
                errors.append(f'row {number}: driver sequence not increasing')
        last[r['generation']] = (r['frame_id'], r['sequence'])
    return errors, sorted(last), sequence_skips


def parse_tegrastats(path):
    values = {'ram_used_mb': [], 'swap_used_mb': [], 'gr3d_pct': [], 'vdd_in_mw': [], 'tj_c': [], 'gpu_c': []}
    patterns = {'ram_used_mb': r'RAM (\d+)/', 'swap_used_mb': r'SWAP (\d+)/', 'gr3d_pct': r'GR3D_FREQ (\d+)%',
                'vdd_in_mw': r'VDD_IN (\d+)mW', 'tj_c': r'tj@([\d.]+)C', 'gpu_c': r'gpu@([\d.]+)C'}
    lines = path.read_text().splitlines()
    for line in lines:
        for key, pattern in patterns.items():
            found = re.search(pattern, line)
            if found:
                values[key].append(float(found.group(1)))
    return {'samples': len(lines)} | {k: {'min': min(v), 'mean': round(sum(v) / len(v), 1), 'max': max(v)}
                                      if v else 'NA' for k, v in values.items()}


def analyze(run, warmup_s=10.0, seconds=90.0, deadline_ms=1000 / 30, tegrastats=None):
    errors = []
    summary = json.loads((run / 'summary.json').read_text())
    rows = []
    for number, line in enumerate((run / 'detections.jsonl').read_text().splitlines(), 1):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            errors.append(f'row {number}: invalid JSON')
    events = [json.loads(line) for line in (run / 'events.jsonl').read_text().splitlines()]
    with (run / 'health.csv').open() as stream:
        health = list(csv.DictReader(stream))
    if len(rows) != summary['published_results']:
        errors.append(f"published_results={summary['published_results']} but {len(rows)} rows")
    if summary.get('failure'):
        errors.append('probe failure: ' + summary['failure'])
    row_errors, generations, skips = check_rows(rows)
    errors += row_errors

    report = {'run': str(run), 'published_rows': len(rows), 'generations': generations,
              'deadline_ms': deadline_ms, 'warmup_s': warmup_s,
              'driver_frames_skipped_between_results': skips,
              'health_samples': len(health)}
    if rows:
        start = summary.get('started_mono_ns') or events[0]['mono_ns']
        first, final = rows[0]['completed_mono_ns'], rows[-1]['completed_mono_ns']
        report['startup_to_first_result_s'] = round((first - start) / 1e9, 3)
        report['full'] = window_stats(rows, start, final + 1, deadline_ms)
        steady_start = first + int(warmup_s * 1e9)
        steady_end = first + int(seconds * 1e9)
        if final < steady_end - int(1e9):
            errors.append('run ended before the steady window')
        report['steady'] = window_stats(rows, steady_start, steady_end, deadline_ms)
        report['warmup_results'] = sum(r['completed_mono_ns'] < steady_start for r in rows)
    else:
        report['full'] = report['steady'] = {'n': 0, 'p50_ms': 'NA', 'p95_ms': 'NA', 'p99_ms': 'NA', 'fps': 'NA'}

    def field(name):
        return summary.get(name, 'NA')
    report['denominators'] = {name: field(name) for name in (
        'dequeued', 'invalid_payloads', 'timeouts', 'copied_frames', 'pool_drop', 'ready_drop',
        'queue_consumed', 'queue_aborted', 'sequence_gaps', 'submitted', 'completed_inferences',
        'published_results', 'empty_results', 'stale_or_stopped_results', 'discarded_before_submit',
        'final_pool_busy')}
    report['denominators']['failed_or_unknown_after_submit'] = (
        summary['submitted'] - summary['completed_inferences'] if 'submitted' in summary else 'NA')
    if 'submitted' in summary and summary['completed_inferences'] != \
            summary['published_results'] + summary['stale_or_stopped_results']:
        errors.append('completed != published + stale')
    report['negotiated_format'] = summary.get('format', 'NA')
    report['driver_timestamp'] = summary.get('driver_timestamp', 'NA')
    if tegrastats:
        report['tegrastats'] = parse_tegrastats(tegrastats)
    report['integrity_errors'] = errors
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=pathlib.Path, required=True)
    parser.add_argument('--warmup', type=float, default=10)
    parser.add_argument('--seconds', type=float, default=90)
    parser.add_argument('--deadline-ms', type=float, default=1000 / 30)
    parser.add_argument('--tegrastats', type=pathlib.Path)
    parser.add_argument('--out', type=pathlib.Path)
    args = parser.parse_args()
    report = analyze(args.run, args.warmup, args.seconds, args.deadline_ms, args.tegrastats)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        with args.out.open('x') as stream:
            stream.write(text + '\n')
    print(text)
    raise SystemExit(1 if report['integrity_errors'] else 0)


if __name__ == '__main__':
    main()
