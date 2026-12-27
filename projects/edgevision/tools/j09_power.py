"""Time-weighted VDD_IN estimates for one fixed replay window. No sensor writes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import time


def rails(root):
    pairs = []
    for hw in root.glob('hwmon*'):
        if (hw/'name').read_text().strip() == 'ina3221':
            for item in hw.glob('in*_label'):
                m = re.fullmatch(r'in(\d+)_label', item.name)
                if m and item.read_text().strip() == 'VDD_IN':
                    pairs.append((hw/f'in{m[1]}_input', hw/f'curr{m[1]}_input'))
    if len(pairs) != 1:
        raise ValueError('expected one INA3221 VDD_IN rail')
    return pairs[0]


def integrate(samples, duration_ns, on_time):
    """[t_ns relative to first due frame, mV, mA]. Clip trapezoids at window boundaries."""
    if duration_ns <= 0 or samples[0][0] > 0 or samples[-1][0] < duration_ns:
        raise ValueError('incomplete rail window')
    points = []
    for ns, mv, ma in samples:
        if mv <= 0 or ma < 0 or (points and not 0 < ns-points[-1][0] <= 300_000_000):
            raise ValueError('invalid or gapped rail samples')
        points.append((ns, mv*ma/1e6))
    joules = 0
    for (a,x),(b,y) in zip(points,points[1:]):
        left, right = max(0, a), min(duration_ns, b)
        if right > left:
            mean = x+(y-x)*((left+right)/2-a)/(b-a)
            joules += mean*(right-left)/1e9
    return dict(rail='VDD_IN', window_ns=duration_ns, mean_w=joules*1e9/duration_ns,
                joules=joules, mj_per_on_time=joules*1000/on_time if on_time else None,
                samples_ns_mv_ma=samples)


def collect(paths, start, duration):
    rows = []
    while True:
        before = time.monotonic_ns()
        mv, ma = [int(p.read_bytes()) for p in paths]
        ns = (before + time.monotonic_ns())//2 - start
        rows.append([ns, mv, ma])
        if ns >= duration:
            return rows
        time.sleep(.1)


def start_monitor(pool: ThreadPoolExecutor, start, duration):
    paths = rails(Path('/sys/class/hwmon'))
    return pool.submit(collect, paths, start, duration)
