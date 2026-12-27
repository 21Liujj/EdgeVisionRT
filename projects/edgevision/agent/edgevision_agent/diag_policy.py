"""Read-only Linux observations and a scheduling recommendation. No device I/O."""
import math
from pathlib import Path
import re
import threading
import time


# Experimental admission thresholds, not thermal safety limits or hardware guarantees.
MIN_MEM_MIB = 4350
MAX_TEMP_C = 80
MAX_CPU_PERCENT = 85
MAX_AGE_MS = 100
DROP_BACKLOG = 2

_PROC = Path('/proc')
_THERMAL = Path('/sys/class/thermal')
_DEV = Path('/dev')


def _cpu_ticks():
    try:
        with (_PROC / 'stat').open(encoding='ascii') as f:
            row = f.readline().split()
        if len(row) < 9 or row[0] != 'cpu':
            return None
        # Guest time is already included in user/nice. Treat iowait as idle.
        values = [int(x) for x in row[1:9]]
        return sum(values), values[3] + values[4]
    except (OSError, ValueError):
        return None


def _memory():
    try:
        with (_PROC / 'meminfo').open(encoding='ascii') as f:
            for line in f:
                match = re.fullmatch(r'MemAvailable:\s+([0-9]+)\s+kB\s*', line)
                if match:
                    return int(match[1]) // 1024
    except (OSError, ValueError):
        pass
    return None


def _temperature():
    values = []
    try:
        for zone in _THERMAL.glob('thermal_zone[0-9]*'):
            try:
                # Jetson can return EAGAIN (None) while an idle zone is power gated.
                milli = int((zone / 'temp').read_bytes() or b'')
                if -40000 <= milli <= 150000:
                    values.append(milli / 1000)
            except (OSError, ValueError):
                continue
    except OSError:
        return None
    return max(values, default=None)


def _nodes():
    try:
        names = sorted(entry.name for entry in _DEV.iterdir())
    except OSError:
        return [], [], False
    video = [f'/dev/{n}' for n in names if re.fullmatch(r'video[0-9]+', n)]
    serial = [f'/dev/{n}' for n in names if re.fullmatch(r'tty(?:USB|ACM)[0-9]+', n)]
    return video, serial, True


def _finite(n):
    return type(n) is int or (type(n) is float and math.isfinite(n))


def _resource_blocks(status):
    mem, cpu, temp = (status.get(k) for k in ('mem_available_mib', 'cpu_percent', 'temp_c'))
    if type(mem) is not int or mem < 0:
        yield 'memory_unknown'
    elif mem < MIN_MEM_MIB:
        yield 'memory_low'
    if not _finite(cpu) or not 0 <= cpu <= 100:
        yield 'cpu_unknown'
    elif cpu >= MAX_CPU_PERCENT:
        yield 'cpu_high'
    if not _finite(temp) or not -40 <= temp <= 150:
        yield 'temperature_unknown'
    elif temp >= MAX_TEMP_C:
        yield 'temperature_high'


class Monitor:
    """Reuse one instance for edge events. A node name gives no stream health."""

    def __init__(self):
        self._alerts = set()
        self._nodes = None
        self._lock = threading.Lock()

    def sample(self) -> dict:
        with self._lock:
            # Bound the CPU window even when diagnostics are minutes apart.
            start = _cpu_ticks()
            cpu = None
            if start is not None:
                time.sleep(0.05)
                end = _cpu_ticks()
                if end is not None:
                    total, idle = end[0] - start[0], end[1] - start[1]
                    if total > 0 and 0 <= idle <= total:
                        cpu = round(100 * (total - idle) / total, 2)
            video, serial, known = _nodes()
            status = dict(mem_available_mib=_memory(), cpu_percent=cpu, temp_c=_temperature(),
                          video_nodes=video, serial_nodes=serial, stream='unknown',
                          sampled_mono_ns=time.monotonic_ns())
            alerts = set(_resource_blocks(status))
            events = []
            if known:
                if not video:
                    alerts.add('video_missing')
                if not serial:
                    alerts.add('serial_missing')
                nodes = set(video + serial)
                if self._nodes is not None:
                    events.extend('removed:' + n for n in sorted(self._nodes - nodes))
                    events.extend('added:' + n for n in sorted(nodes - self._nodes))
                self._nodes = nodes
            else:
                alerts.add('nodes_unknown')
                alerts.update(self._alerts & {'video_missing', 'serial_missing'})
            events.extend('alert:' + a for a in sorted(alerts - self._alerts))
            events.extend('clear:' + a for a in sorted(self._alerts - alerts))
            self._alerts = alerts
            return dict(status, alerts=sorted(alerts), events=events)


def plan(status, *, age_ms=None, backlog=0, uncertain=False, tracking=False,
         busy=False, requested=False) -> dict:
    """Pure policy. requested=True is a text-only query, never an image override."""
    status = status if isinstance(status, dict) else {}
    nodes = status.get('video_nodes')
    queue_ok = type(backlog) is int and backlog >= 0
    if not isinstance(nodes, list) or not nodes:
        vision, detail = 'offline', 'no_video'
    elif age_ms is None:
        vision, detail = 'offline', 'no_frame'
    elif not _finite(age_ms) or not 0 <= age_ms <= MAX_AGE_MS:
        vision, detail = 'drop', 'frame_expired_or_invalid'
    elif not queue_ok or backlog >= DROP_BACKLOG:
        vision, detail = 'drop', 'backlog'
    elif tracking is True and uncertain is False:
        vision, detail = 'track', 'stable_track'
    else:
        vision, detail = 'detect', 'fresh_frame'

    block = next(_resource_blocks(status), None)
    if any(type(v) is not bool for v in (requested, uncertain, tracking, busy)) or not queue_ok:
        action, reason = 'skip', 'invalid_input'
    elif not requested and vision in ('offline', 'drop'):
        action, reason = 'skip', detail
    elif not requested and not uncertain:
        action, reason = 'skip', 'no_review_needed'
    elif busy or backlog:
        action, reason = 'defer', 'busy' if busy else 'backlog'
    elif block:
        action, reason = 'defer', block
    else:
        action, reason = 'allow', 'manual_text' if requested else 'uncertain_frame'
    return dict(vision=vision, vision_reason=detail, qwen=action, reason=reason)
