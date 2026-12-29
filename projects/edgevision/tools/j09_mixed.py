"""Clocked, in-memory visual replay. Compare identical releases, including tardy jobs."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

from j09_board import board, PROFILES, Scheduler, now
from j12_rgbd import run, digest

ORDER = ['burst', 'spread', 'spread', 'burst']
DEPTH_ORDER = ['spread', 'depth_first', 'depth_first', 'spread']
BALANCE_ORDER = ['depth_first', 'balanced', 'balanced', 'depth_first']
HZ = 30


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def schedule(relative=False):
    periods = dict(PROFILES['mixed'])
    if relative:
        periods['relative'] = 6
    return periods


def stats(rows, n, rgbd, relative=False):
    periods = schedule(relative)
    expected = {(task, r) for task, p in periods.items() for r in range(0, n, p)}
    last, seen = 0, set()
    tick = lambda i: i*1000000000//HZ
    for task, r, i, start, end, due, count in rows:
        check((task, r) in expected and (task, r) not in seen, 'request')
        seen.add((task, r))
        check(r <= i < r+periods[task] and i < n, 'wrong input')
        check(max(last, tick(i)) <= start < end and due == tick(r+periods[task]), 'clock')
        check(count >= 0 and (task != 'depth' or bool(count) == rgbd), 'sensor')
        check(task != 'relative' or (not rgbd and count == 1), 'relative map')
        last = end
    check(expected == seen, 'missing request')
    result = {}
    for task in periods:
        sub = [row for row in rows if row[0] == task]
        times = sorted((row[4]-tick(row[1]))/1e6 for row in sub)
        result[task] = dict(requested=len(sub), on_time=sum(r[4] <= r[5] for r in sub),
                            delayed_input=sum(r[1] != r[2] for r in sub),
                            response_p95_ms=round(times[math.ceil(.95*len(times))-1], 4),
                            nonempty=sum(r[-1] > 0 for r in sub))
    return result


def timeliness(trace):
    """Cut off all branches at the same first tick, independent of their own period."""
    result = {}
    for task in schedule(True):
        rows = [r for r in trace if r[0]==task]
        result[task] = dict(first_tick=sum(r[4] <= (r[1]+1)*1000000000//HZ for r in rows),
                            max_gap_ms=round(max(b[4]-a[4] for a,b in zip(rows, rows[1:]))/1e6, 4))
    return result


def replay(runner, data, costs, policy):
    runner.reset()
    plan = Scheduler(runner.periods, policy, HZ, costs)
    rows, outputs, available = [], [], []
    latest = {}

    def publish(frame, task, row):
        latest[task] = (frame, row)

    origin = now()
    for i, (im, pair) in enumerate(data):
        due = origin+plan.tick(i)
        delay = due-now()
        if delay > 0:
            time.sleep(delay/1e9)
        _, trace = runner.step(plan, im, i, origin, pair, publish)
        check(all(latest[t][0] == i for t, *_ in trace), 'delivery')
        dep = latest['depth'][1]
        check(dep['valid'] if pair is not None else dep['reason']=='NO_SENSOR', 'pairing')
        outputs.append([i, latest['detect'][1], dep['targets'], dep['valid_pixels']])
        rows.extend(trace)
        if runner.mono is not None and i % 6 == 0:
            from j12_order import available_kib
            available.append(available_kib())
    check(not plan.pending, 'incomplete period')
    sha = hashlib.sha256(json.dumps(outputs, allow_nan=False, sort_keys=True).encode()).hexdigest()
    return dict(policy=policy, outputs_sha256=sha, available_kib=available,
                stats=stats(rows, len(data), data[0][1] is not None, runner.mono is not None),
                trace=rows)


def bench(args):
    import cv2
    from j12_replay import inputs
    cv2.setNumThreads(1)
    paths = {k:Path(os.environ['V'+k.upper()]) for k in ('pose', 'det', 'kpt', 'segment')}
    if args.rgbd:
        source = run(args.rgbd)
        raw_id = source['sample_sha256']
        data = list(inputs(args.rgbd, source))[:24]
        check(len(data) == 24, 'need 24 TUM pairs')
    else:
        raw_id = digest(args.clip)
        cap = cv2.VideoCapture(str(args.clip))
        data = []
        try:
            for _ in range(120):
                ok, bgr = cap.read()
                check(ok, 'short clip')
                data.append((bgr, None))
        finally:
            cap.release()

    check(not args.relative or args.clip, 'relative branch requires RGB-only video')
    balance_trial = getattr(args, 'balance_trial', False)
    check(not balance_trial or (args.relative and args.clip and not args.depth_trial), 'balance setup')
    with board('mixed', args.engine, args.lib, paths, mono_path=args.relative) as runner:
        # Warm every scheduled branch on each of the first six inputs. Conditional
        # keypoints only run for actual hand proposals. Reset at every new replay.
        samples = {t:[] for t in runner.periods}
        for i, (im, pair) in enumerate(data[:6]):
            results = {}
            for task in runner.periods:
                start = now()
                results[task] = runner.run_task(task, im, i, pair, results)
                if i:
                    samples[task].append(now()-start)
        costs = {k:sorted(v)[2] for k, v in samples.items()}
        order = BALANCE_ORDER if balance_trial else DEPTH_ORDER if args.depth_trial else ORDER
        runs = [replay(runner, data, costs, policy) for policy in order]
    result = dict(hz=HZ, frames=len(data), rgbd=bool(args.rgbd), source_sha256=raw_id,
                  shape=list(data[0][0].shape), periods=runner.periods, cost_ns=costs,
                  binaries={k:digest(p) for k,p in dict(paths, detect=args.engine, lib=args.lib).items()},
                  fields='task release input start_ns end_ns deadline_ns nonempty_count'.split(),
                  code={p:digest(Path(__file__).with_name(p+'.py')) for p in
                        ('j09_mixed','j09_board','j12_map','j09_specialists','j09_dock','j09_ego')},
                  note='Predecoded RAM to latest in-process slot. Deadline from nominal release. Metric depth unavailable on RGB. '
                       'Deferral selects a newer frame. No ground truth or camera latency.', runs=runs)
    if args.relative:
        if args.depth_trial or balance_trial:
            result['balance_trial' if balance_trial else 'depth_trial'] = True
            for item in runs:
                item['timeliness'] = timeliness(item['trace'])
        result['binaries']['relative'] = digest(args.relative)
        for name in ('j12_mono', 'j12_order'):
            result['code'][name] = digest(Path(__file__).with_name(name+'.py'))
    verify(result)
    with args.out.open('x') as f:
        f.write(json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n')
    return result


def verify(report):
    relative = 'relative' in report['binaries']
    check(report['hz']==HZ and report['periods']==schedule(relative), 'setup')
    check(report['frames'] == (24 if report['rgbd'] else 120), 'length')
    runs = report['runs']
    depth_trial = report.get('depth_trial', False)
    balance_trial = report.get('balance_trial', False)
    check(not (depth_trial and balance_trial), 'conflicting trials')
    trial = depth_trial or balance_trial
    check(not trial or (relative and not report['rgbd']), 'no relative maps')
    order = BALANCE_ORDER if balance_trial else DEPTH_ORDER if depth_trial else ORDER
    check([r['policy'] for r in runs] == order, 'order')
    check(len({r['outputs_sha256'] for r in runs})==1, 'primary results changed')
    for r in runs:
        check(stats(r['trace'], report['frames'], report['rgbd'], relative)==r['stats'], 'summary')
        if relative:
            check(len(r['available_kib']) == 20 and min(r['available_kib']) > 0, 'memory')
        if trial:
            check(timeliness(r['trace']) == r['timeliness'], 'first tick')
        if r['policy']=='burst':
            check(all(j['delayed_input']==0 for j in r['stats'].values()), 'baseline')
    for task in report['periods']:
        print(task, ' '.join(str(r['stats'][task]['on_time'])+'/'+str(r['stats'][task]['requested'])
                             for r in runs), 'P95', [r['stats'][task]['response_p95_ms'] for r in runs],
              'first tick', [r['timeliness'][task]['first_tick'] for r in runs] if trial else '-')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    for field in ('rgbd', 'clip', 'verify'):
        source.add_argument('--'+field, type=Path)
    for field in ('engine', 'lib', 'out', 'relative'):
        parser.add_argument('--'+field, type=Path)
    trial = parser.add_mutually_exclusive_group()
    trial.add_argument('--depth-trial', action='store_true', help='test tie break with --relative and --clip')
    trial.add_argument('--balance-trial', action='store_true', help='compare depth_first and balanced on RGB')
    args = parser.parse_args()
    if (args.depth_trial or args.balance_trial) and not (args.clip and args.relative):
        parser.error('trial requires --clip and --relative')
    if args.verify:
        verify(json.loads(args.verify.read_bytes()))
    elif all((args.lib, args.engine, args.out)):
        bench(args)
    else:
        parser.error('supply --engine --lib --out for replay')
