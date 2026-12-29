"""Offline accounting for a finished j01_usb_run.sh directory. No camera access."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

from j01_stats import analyze, window_stats

NS = 1_000_000_000
INPUTS = ('exit_code', 'probe/summary.json', 'probe/events.jsonl', 'probe/health.csv',
          'probe/detections.jsonl', 'tegrastats.log')
FIELDS = {'ram_mb': r'\bRAM (\d+)/', 'swap_mb': r'\bSWAP (\d+)/', 'tj_c': r'\btj@([\d.]+)C',
          'gpu_c': r'\bgpu@([\d.]+)C', 'vdd_in_mw': r'\bVDD_IN (\d+)mW'}


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def mean(values):
    return round(sum(values)/len(values), 3) if values else None


def telemetry(path):
    # tegrastats has a local wall clock rounded to seconds. Do not join it to frame time.
    samples = []
    for raw in path.read_text(encoding='utf8').splitlines():
        try:
            stamp = datetime.strptime(raw[:19], '%m-%d-%Y %H:%M:%S')
        except ValueError:
            stamp = None
        values = {}
        for field, pattern in FIELDS.items():
            match = re.search(pattern, raw)
            if match:
                values[field] = float(match.group(1))
        samples.append((stamp, values))
    timed = [(t, v) for t, v in samples if t is not None]
    steps = [int((t-b).total_seconds()) for (b,_), (t,_) in zip(timed, timed[1:])]
    ordered = bool(timed) and all(d >= 0 for d in steps)
    elapsed = [(int((t-timed[0][0]).total_seconds()), v) for t, v in timed] if ordered else []
    span = elapsed[-1][0] if elapsed else None
    blocks = {}
    for sec, values in elapsed:
        blocks.setdefault(sec//60, []).append(values)
    trends = []
    for number, rows in blocks.items():
        block = dict(wall_minute=number+1, samples=len(rows))
        for name in FIELDS:
            series = [v[name] for v in rows if name in v]
            block[name] = dict(n=len(series), mean=mean(series), max=max(series, default=None))
        trends.append(block)
    memory = {}
    for name in ('ram_mb', 'swap_mb'):
        observed = [(sec, v[name]) for sec, v in elapsed if name in v]
        head = mean([x for sec,x in observed if sec < 60])
        tail = mean([x for sec,x in observed if span-sec < 60])
        memory[name] = dict(first=observed[0][1] if observed else None,
                            last=observed[-1][1] if observed else None,
                            first_60s_mean=head, last_60s_mean=tail,
                            delta_60s_mean=round(tail-head, 3) if head is not None and tail is not None else None)
    return dict(clock='local wall, second resolution, independent of probe monotonic time',
                samples=len(samples), timestamped=len(timed), span_s=span,
                unique_wall_seconds=len(set(t for t,_ in timed)), duplicate_seconds=steps.count(0),
                backward_steps=sum(d < 0 for d in steps), max_spacing_s=max(steps, default=None),
                missing_seconds=sum(max(0,d-1) for d in steps) if ordered else None,
                with_temperature_and_power=sum(all(k in v for k in ('tj_c', 'gpu_c', 'vdd_in_mw'))
                                               for _,v in timed),
                field_counts={k:sum(k in v for _,v in samples) for k in FIELDS},
                system_memory=memory, wall_minutes=trends)


def uint(value):
    if type(value) is not int or value < 0:
        raise ValueError('invalid count or timestamp')
    return value


def public_window(stats):
    return {k:v for k,v in stats.items() if k not in ('start_ns', 'end_ns')}


def probe_data(report, run, seconds, warmup, deadline):
    probe = run/'probe'
    errors, warnings = report['errors'], report['warnings']
    summary = json.loads((probe/'summary.json').read_text(encoding='utf8'))
    if summary['failure']:
        errors.append('INTERRUPTED' if summary['failure'] == 'INTERRUPTED' else 'PROBE_FAILURE')
    stats = analyze(probe, warmup, seconds, deadline, run/'tegrastats.log')
    # Never copy raw error strings, paths, detections, event text, labels or device IDs.
    if stats['integrity_errors']:
        errors.append('J01_STATS_INTEGRITY')
    report['j01_stats_error_count'] = len(stats['integrity_errors'])
    report['tegrastats'] = stats['tegrastats']
    report['generations'] = [uint(g) for g in stats['generations']]
    report['driver_skips_between_published'] = stats['driver_frames_skipped_between_results']
    report['published_rows'] = stats['published_rows']
    report['steady'] = public_window(stats['steady'])
    report['full_until_last_result'] = public_window(stats['full'])
    report['startup_to_first_result_s'] = stats.get('startup_to_first_result_s')
    fmt = summary['format']
    report['format'] = {k:uint(fmt[k]) for k in ('width','height','stride','sizeimage',
                                                'interval_num','interval_den','driver_buffers')}
    report['format']['fourcc'] = fmt['fourcc'] if fmt.get('fourcc') in ('YUYV', 'MJPG') else 'other'
    counters = stats['denominators']
    for name, value in counters.items():
        if name != 'failed_or_unknown_after_submit':
            uint(value)
    report['denominators'] = counters
    c = counters
    tests = {
        'dequeued': c['copied_frames'] + c['invalid_payloads'] + c['pool_drop'],
        'copied_frames': c['queue_consumed'] + c['queue_aborted'] + c['ready_drop'],
        'queue_consumed': c['submitted'] + c['discarded_before_submit'],
        'submitted': c['completed_inferences'],
        'completed_inferences': c['published_results'] + c['stale_or_stopped_results'],
        'published_results': stats['published_rows'],
        'final_pool_busy': 0,
    }
    report['counter_residuals'] = {k:c[k]-value for k,value in tests.items()}
    if any(report['counter_residuals'].values()):
        errors.append('COUNTER_MISMATCH')
    if len(stats['generations']) > 1:
        # Capture/queue counters in the probe summary come from its last backend snapshot.
        errors.append('MULTIPLE_GENERATIONS_COUNTER_SCOPE')
    start = uint(summary['started_mono_ns'])
    stop = uint(summary['stop_requested_mono_ns'])
    event = [json.loads(row) for row in (probe/'events.jsonl').read_text(encoding='utf8').splitlines()]
    if not event or event[-1]['event'] != 'final':
        errors.append('NO_FINAL_EVENT')
    elif (event[-1]['capture'] != 'IDLE' or event[-1]['resources_live'] is not False
          or event[-1]['model'] != 'UNLOADED' or event[-1]['mono_ns'] < stop):
        errors.append('UNCLEAN_STOP')
    if any(a['mono_ns'] > b['mono_ns'] for a,b in zip(event, event[1:])):
        errors.append('EVENT_CLOCK_ORDER')
    if any(e['capture'] == 'ERROR' or e['model'] == 'ERROR' for e in event):
        errors.append('STATE_ERROR')
    recoveries = sum(e['event'] == 'capture_state' and e['capture'] == 'RECOVERING' for e in event)
    report.update(recovery_state_entries=recoveries, stop_ms=uint(summary['stop_ns'])/1e6,
                  start_to_stop_s=(stop-start)/NS)
    if recoveries:
        warnings.append('RECOVERY_OBSERVED')
    with (probe/'health.csv').open(encoding='utf8', newline='') as f:
        health = list(csv.DictReader(f))
    ticks = [uint(int(row['mono_ns'])) for row in health]
    if not ticks or ticks[0] < start or ticks[-1] > stop or any(a >= b for a,b in zip(ticks, ticks[1:])):
        errors.append('HEALTH_CLOCK_OR_EMPTY')
    if any(h['capture'] == 'ERROR' or h['model'] == 'ERROR' for h in health):
        errors.append('HEALTH_ERROR')
    for k in ('published_results', 'completed_inferences', 'stale_or_stopped_results'):
        series = [uint(int(h[k])) for h in health]
        if any(a > b for a,b in zip(series, series[1:] + [c[k]])):
            errors.append('HEALTH_COUNTER_ORDER')
    edges = [start, *ticks, stop]
    report['health'] = dict(samples=len(ticks), running=sum(h['capture'] == 'RUNNING' for h in health),
                            max_gap_including_edges_ms=max(b-a for a,b in zip(edges,edges[1:]))/1e6)
    if not stats['published_rows']:
        errors.append('NO_RESULTS')
        return
    buckets = [[] for _ in range((seconds+59)//60)]
    first = previous = None
    longest = after = 0
    with (probe/'detections.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            done = uint(row['completed_mono_ns'])
            dq = uint(row['host_dq_ns'])
            if dq < start or done > stop or not isinstance(row['detections'], list):
                raise ValueError('invalid row')
            if first is None:
                first = done
            if previous is not None:
                longest = max(longest, done-previous)
            previous = done
            if done >= first + seconds*NS:
                after += 1
                continue
            buckets[(done-first)//(60*NS)].append(dict(completed_mono_ns=done, host_dq_ns=dq,
                                                        detections=bool(row['detections'])))
    if stop-first < seconds*NS:
        errors.append('EARLY_STOP')
    empty = stats['full']['empty_results']
    if not empty <= c['empty_results'] <= empty + c['stale_or_stopped_results']:
        errors.append('EMPTY_RESULT_MISMATCH')
    minutes = []
    for index, rows in enumerate(buckets):
        lo = first + index*60*NS
        hi = min(first + seconds*NS, lo + 60*NS)
        block = public_window(window_stats(rows, lo, hi, deadline))
        minutes.append(dict(minute=index+1, **block))
    in_budget = sum(m['n'] for m in minutes)
    if in_budget + after != stats['published_rows']:
        errors.append('MINUTE_DENOMINATOR')
    if any(not m['n'] for m in minutes):
        errors.append('EMPTY_MINUTE')
    report.update(minutes=minutes, in_budget=in_budget, after_budget=after,
                  first_to_stop_s=(stop-first)/NS, longest_adjacent_result_gap_ms=longest/1e6,
                  last_result_to_stop_ms=(stop-previous)/1e6,
                  longest_gap_including_start_stop_ms=max(first-start, longest, stop-previous)/1e6)


def audit(run, seconds=1800, warmup=10, deadline=1000/30):
    if not (isinstance(seconds, int) and 0 <= warmup < seconds <= 1800 and 0 < deadline < float('inf')):
        raise ValueError('invalid timing arguments')
    files = {name:run/name for name in INPUTS}
    if (run/'context.txt').is_file():
        files['context.txt'] = run/'context.txt'
    report = dict(scope='offline J01 single-flight preflight', seconds=seconds, warmup_s=warmup,
                  deadline_ms=deadline, errors=[], warnings=[], input_sha256={},
                  source_sha256={p.name:sha(p) for p in (Path(__file__), Path(__file__).with_name('j01_stats.py'))})
    errors, warnings = report['errors'], report['warnings']
    missing = [name for name,path in files.items() if not path.is_file()]
    if missing:
        report['missing'] = missing
        errors.append('MISSING_INPUT')
    try:
        report['input_sha256'] = {name:sha(path) for name,path in files.items() if name not in missing}
        if 'exit_code' not in missing:
            code = int(files['exit_code'].read_text().strip())
            report['exit_code'] = code
            if code:
                errors.append('EXTERNAL_TIMEOUT' if code == 124 else 'NONZERO_EXIT')
        if 'context.txt' in files and 'WARNING: camera still held' in files['context.txt'].read_text(errors='replace'):
            errors.append('CAMERA_STILL_HELD')
        if 'tegrastats.log' not in missing:
            metrics = report['telemetry'] = telemetry(files['tegrastats.log'])
            if not metrics['samples'] or metrics['span_s'] is None or not all(metrics['field_counts'].values()):
                errors.append('MISSING_TELEMETRY')
            elif (metrics['span_s'] < seconds-1 or metrics['missing_seconds'] or
                  metrics['with_temperature_and_power'] < metrics['samples'] or
                  any(n < metrics['samples'] for n in metrics['field_counts'].values())):
                warnings.append('PARTIAL_TELEMETRY')
        if not missing:
            probe_data(report, run, seconds, warmup, deadline)
        if any(sha(files[k]) != v for k,v in report['input_sha256'].items()):
            errors.append('INPUT_CHANGED')
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError):
        errors.append('MALFORMED_OR_UNREADABLE_INPUT')
    report['errors'] = sorted(set(errors))
    report['status'] = 'FAILED' if errors else ('COMPLETE_WITH_WARNINGS' if warnings else 'COMPLETE')
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run', type=Path, required=True, help='wrapper output directory containing probe/')
    cli.add_argument('--seconds', type=int, default=1800)
    cli.add_argument('--warmup', type=int, default=10)
    cli.add_argument('--deadline-ms', type=float, default=1000/30)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    result = audit(args.run, args.seconds, args.warmup, args.deadline_ms)
    with args.out.open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('telemetry', 'minutes', 'input_sha256')}))
    raise SystemExit(int(bool(result['errors'])))
