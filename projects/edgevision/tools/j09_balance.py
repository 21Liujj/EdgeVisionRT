"""Compare paired J09 trials, or simulate schedules against archived request costs."""
import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path

from j09_mixed import HZ, Scheduler, check, stats, timeliness, verify
from j09_object_score import decode


def simulate(periods, estimates, n, requests, policy):
    """Virtual clock. Freeze job costs by original release, even if input changes."""
    plan = Scheduler(periods, policy, HZ, estimates)
    clock, rows = 0, []
    for i in range(n):
        plan.issue(i)
        clock = max(clock, plan.tick(i))
        while True:
            job = plan.take(clock)
            if not job:
                break
            t, release, due = job
            duration, count = requests[t, release]
            rows.append((t, release, i, clock, clock+duration, due, count))
            clock += duration
            plan.record(t, duration)
    check(not plan.pending and len(rows) == len(requests), 'lost request')
    return dict(policy=policy, stats=stats(rows, n, False, True), timeliness=timeliness(rows),
                trace=rows)


def compare(reports, simulation):
    check(reports, 'no trials')
    groups = {'depth_first': [], 'balanced': []}
    seen = set()
    for report in reports:
        with redirect_stdout(io.StringIO()):
            verify(report)
        key = hashlib.sha256(json.dumps([r['trace'] for r in report['runs']]).encode()).digest()
        check(key not in seen, 'duplicate trial')
        seen.add(key)
        check(report.get('depth_trial' if simulation else 'balance_trial') is True,
              'choose depth trials for simulation and balance trials for board results')
        for field in ('hz', 'frames', 'periods', 'binaries', 'shape', 'source_sha256', 'code'):
            check(report[field] == reports[0][field], 'incompatible '+field)
        check(report['runs'][0]['outputs_sha256'] == reports[0]['runs'][0]['outputs_sha256'],
              'primary results differ across trials')
        check(set(report['cost_ns']) == set(report['periods'])
              and all(type(x) is int and x > 0 for x in report['cost_ns'].values()), 'warm-up costs')
        for run in report['runs']:
            if not simulation:
                groups[run['policy']].append(run)
            elif run['policy'] == 'depth_first':
                requests = {(t, r): (end-start, count)
                            for t, r, _, start, end, _, count in run['trace']}
                for policy, items in groups.items():
                    items.append(simulate(report['periods'], report['cost_ns'], report['frames'],
                                          requests, policy))
    result = {'mode': 'frozen service time simulation' if simulation else 'measured board traces'}
    for policy, items in groups.items():
        out = result[policy] = dict(runs=len(items))
        if not simulation:
            out['min_available_kib'] = min(min(r['available_kib']) for r in items)
        for t in reports[0]['periods']:
            agg = {key: sum(r['stats'][t][key] for r in items)
                   for key in ('requested', 'on_time', 'delayed_input')}
            agg['first_tick'] = sum(r['timeliness'][t]['first_tick'] for r in items)
            agg['p95_ms_by_run'] = [r['stats'][t]['response_p95_ms'] for r in items]
            agg['max_gap_ms'] = max(r['timeliness'][t]['max_gap_ms'] for r in items)
            out[t] = agg
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--simulate', action='store_true',
                        help='use --depth-trial service times without images, inference, or real waiting')
    parser.add_argument('reports', type=Path, nargs='+')
    args = parser.parse_args()
    print(json.dumps(compare([decode(p.read_bytes()) for p in args.reports], args.simulate),
                     indent=2, allow_nan=False))
