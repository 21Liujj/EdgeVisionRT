#!/usr/bin/env python3
"""J09 resource and latency measurement around any command.

  j09_monitor.py --out NEW_DIR [--results results.jsonl] -- command args...

Samples /proc (process-tree CPU and RSS, MemAvailable, SwapFree) and tegrastats (GPU, temperature, power) while
the command runs. With --results, lines carrying completed_mono_ns give the longest no-result time, and lines
that also carry host_dq_ns give result latency (frame age at completion), as written by the J01 camera probe.
tegrastats GR3D is a sampled utilisation, not GPU execution time; RSS sums count shared pages per process.
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from j01_stats import nearest_rank, parse_tegrastats

TICK = os.sysconf('SC_CLK_TCK')
PAGE = os.sysconf('SC_PAGE_SIZE')


def tree_usage(root):
    """CPU ticks per live pid and summed RSS bytes of root and its descendants."""
    stats = {}
    for entry in pathlib.Path('/proc').iterdir():
        if entry.name.isdigit():
            try:
                fields = (entry / 'stat').read_text().rsplit(') ', 1)[1].split()
            except (OSError, IndexError):
                continue
            stats[int(entry.name)] = (int(fields[1]), int(fields[11]) + int(fields[12]), int(fields[21]) * PAGE)
    members, frontier = set(), [root]
    while frontier:
        pid = frontier.pop()
        if pid in stats and pid not in members:
            members.add(pid)
            frontier += [child for child, value in stats.items() if value[0] == pid]
    return {pid: stats[pid][1] for pid in members}, sum(stats[pid][2] for pid in members)


def meminfo():
    values = dict(line.split(':', 1) for line in pathlib.Path('/proc/meminfo').read_text().splitlines())
    return {k: int(values[k].split()[0]) // 1024 for k in ('MemAvailable', 'SwapFree')}


def result_timing(rows):
    done = [r['completed_mono_ns'] for r in rows if 'completed_mono_ns' in r]
    latency = [(r['completed_mono_ns'] - r['host_dq_ns']) / 1e6 for r in rows
               if 'completed_mono_ns' in r and 'host_dq_ns' in r]
    gaps = [(b - a) / 1e6 for a, b in zip(done, done[1:])]
    return {'results': len(done),
            'longest_no_result_ms': max(gaps) if gaps else 'NA',
            'result_interval_ms': {p: nearest_rank(gaps, q) for p, q in (('p50', .5), ('p95', .95), ('p99', .99))},
            'frame_age_ms': {p: nearest_rank(latency, q) for p, q in (('p50', .5), ('p95', .95), ('p99', .99))}
            if latency else 'NA'}


def span(values):
    return {'min': min(values), 'mean': round(sum(values) / len(values), 1), 'max': max(values)} if values else 'NA'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    parser.add_argument('--results', type=pathlib.Path)
    parser.add_argument('--interval', type=float, default=0.5)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('command required after --')
    args.out.mkdir(parents=True, exist_ok=False)
    log = (args.out / 'tegrastats.log').open('x')
    try:
        tegra = subprocess.Popen(['tegrastats', '--interval', str(int(args.interval * 1000))], stdout=log)
    except FileNotFoundError:
        tegra = None
    samples, previous = [], {}
    start = last = time.monotonic()
    try:
        with (args.out / 'command.log').open('x') as output:
            child = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
            while child.poll() is None:
                time.sleep(args.interval)
                now = time.monotonic()
                ticks, rss = tree_usage(child.pid)
                used = sum(v - previous.get(pid, 0) for pid, v in ticks.items())
                previous = ticks
                if ticks:
                    samples.append({'t_s': round(now - start, 2), 'cpu_pct': round(100 * used / TICK / (now - last), 1),
                                    'rss_mb': rss // 2 ** 20, **meminfo()})
                last = now
    finally:
        if tegra:
            tegra.terminate()
            tegra.wait()
        log.close()
    (args.out / 'resources.jsonl').write_text(''.join(json.dumps(s) + '\n' for s in samples))
    report = {'command': command, 'exit_code': child.returncode, 'wall_s': round(time.monotonic() - start, 2),
              'samples': len(samples),
              **{k: span([s[k] for s in samples]) for k in ('cpu_pct', 'rss_mb', 'MemAvailable', 'SwapFree')},
              'tegrastats': parse_tegrastats(args.out / 'tegrastats.log') if tegra else 'NA'}
    if args.results and args.results.exists():
        report['timing'] = result_timing([json.loads(x) for x in args.results.read_text().splitlines()])
    (args.out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    raise SystemExit(child.returncode)


if __name__ == '__main__':
    main()
