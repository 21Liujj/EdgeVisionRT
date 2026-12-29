"""Offline, generation-local IMU and clock audit for mcu_bridge_probe --imu 1 --clock 1.

Run on finished JSONL files. Reported quality is transport/producer evidence only.
"""
import argparse
from collections import Counter, deque
import json
import math
from pathlib import Path
import struct

from j06_protocol import Frame, HELLO, IMU, SENSOR_INFO, SET_SESSION
from j06_serial import audit, ranks, require, sha

# source-v2: edgevision/imu_stream.h, imu_stream.cc and edge_protocol.c
FLAGS = {1: 'missing_metadata', 2: 'unsupported_metadata', 4: 'producer_invalid',
         8: 'reserved_flags', 16: 'timestamp_mismatch', 32: 'clipped',
         64: 'stale', 128: 'uncalibrated', 256: 'known_bias',
         512: 'index_gap', 1024: 'clock_backwards'}
META = ('sensor_kind', 'requested_odr_hz', 'accel_range', 'gyro_range',
        'timestamp_kind', 'coordinate_frame')
AXES = ('ax', 'ay', 'az', 'gx', 'gy', 'gz')
ACCEL_LSB_PER_G = (16384, 8192, 4096, 2048)
GYRO_LSB_PER_DPS = (131, 65.5, 32.8, 16.4)


def uint(value, bits):
    require(type(value) is int and 0 <= value < 1 << bits, f'expected uint{bits}')
    return value


def key(event):
    return uint(event['generation'], 64), uint(event['session_id'], 32)


def percentiles(values):
    return dict(ranks(values), max_us=max(values, default=None))


def check_vector(values, expected):
    if expected is None:
        require(values is None, 'SI values without supported metadata')
        return
    require(isinstance(values, list) and len(values) == 3
            and all(type(v) in (int, float) and math.isclose(v, ref, rel_tol=1e-12, abs_tol=1e-12)
                    for v, ref in zip(values, expected)), 'nominal SI mismatch')


def check_time(pairs, event, sensor, host, scale):
    """Repeat the v2 clock model using integer twice-offsets to keep half microseconds."""
    now = host // 1000
    fresh = [p for p in pairs if 0 <= now-p['t4_us'] < 3000000]
    theta = width = expected = None
    if len(fresh) >= 3:
        p = min(fresh, key=lambda p: (p['rtt_us'], -p['t4_us']))
        twice = (p['t2_us']-p['t1_us']) + (p['t3_us']-p['t4_us'])
        theta, width = twice/2, p['rtt_us']/2
        value = (2*sensor-twice)*500
        if scale and 0 <= value < (1 << 64):
            expected = value
    require(type(event['clock_theta_us']) is not bool and type(event['clock_interval_halfwidth_us']) is not bool
            and event['clock_theta_us'] == theta and event['clock_interval_halfwidth_us'] == width,
            'clock parameters differ from fresh pairs')
    actual = event['estimated_host_sample_ns']
    if actual is not None:
        uint(actual, 64)
    require(actual == expected, 'clock estimate mismatch')
    return None if actual is None else (host-actual)/1000


class Session:
    def __init__(self, generation):
        self.generation = generation
        self.info = None
        self.conflict = False
        self.pairs = deque(maxlen=8)
        self.first = self.last = None
        self.count = self.valid = self.estimated = self.missing = self.scale_known = 0
        self.wraps = self.longest_gap = 0
        self.flags, self.clipped = Counter(), Counter()
        self.sensor_dt, self.host_dt, self.age = [], [], []
        self.raw_min, self.raw_max, self.raw_sum = [32767]*6, [-32768]*6, [0]*6
        self.bias_only = 0

    def metadata(self, info):
        if self.info is not None and self.info != info:
            self.conflict = True
        self.info = info

    def sample(self, e, frame):
        idx, *axes, wire = struct.unpack('<I6hH', frame.payload)
        require(uint(e['sample_index'], 32) == idx and uint(e['sensor_time_us'], 64) == frame.timestamp_us
                and uint(e['wire_flags'], 16) == wire and e['raw_axes'] == axes
                and all(type(a) is int for a in e['raw_axes']), 'wire sample mismatch')
        host = uint(e['host_rx_mono_ns'], 64)
        sensor = frame.timestamp_us
        delta = 1
        if self.last is not None:
            prev, ts, rx = self.last
            delta = (idx-prev) & 0xffffffff
            require(0 < delta < 0x80000000, 'duplicate or backwards IMU index')
            require(sensor >= ts and host >= rx, 'IMU timestamp regression')
            self.missing += delta-1
            self.longest_gap = max(self.longest_gap, delta-1)
            self.wraps += idx < prev
            self.sensor_dt.append(sensor-ts)
            self.host_dt.append((host-rx)/1000)
        else:
            self.first = idx
        self.last = idx, sensor, host

        flags = uint(e['quality_flags'], 32)
        # KnownBias is selected by the host. It is not measured by the IMU.
        expected = 128 | (flags & 256)
        if not wire & 1:
            expected |= 4
        if wire & ~3:
            expected |= 8
        if delta > 1:
            expected |= 512
        for i, (name, raw) in enumerate(zip(AXES, axes)):
            self.raw_min[i] = min(raw, self.raw_min[i])
            self.raw_max[i] = max(raw, self.raw_max[i])
            self.raw_sum[i] += raw
            if raw in (-32768, 32767):
                self.clipped[name] += 1
                expected |= 32

        scale = False
        if self.info is None:
            expected |= 1
        else:
            kind, rate, acc, gyro, stamp, coord = self.info
            if (self.conflict or kind != 1 or not rate or acc > 3 or gyro > 3
                    or stamp not in (1, 2) or coord != 0):
                expected |= 2
            else:
                scale = True
                if bool(wire & 2) != (stamp == 1):
                    expected |= 16
        require(e['scale_known'] is scale, 'scale flag mismatch')
        require(uint(e['timestamp_kind'], 8) == (self.info[4] if scale else 0)
                and uint(e['coordinate_frame'], 8) == 0, 'IMU metadata mismatch')
        # Same nominal MPU6050 conversions as ImuStream. No offset correction.
        check_vector(e['accel_mps2'], [x*9.80665/ACCEL_LSB_PER_G[acc] for x in axes[:3]] if scale else None)
        check_vector(e['gyro_rads'], [math.radians(x)/GYRO_LSB_PER_DPS[gyro] for x in axes[3:]] if scale else None)
        require(flags == expected, 'quality flags mismatch')
        require(e['valid'] is (flags & ~(128 | 512) == 0), 'valid flag mismatch')
        self.bias_only += (flags & ~(128 | 512)) == 256
        self.flags.update(name for bit, name in FLAGS.items() if flags & bit)
        self.count += 1
        self.valid += e['valid']
        self.scale_known += scale
        age = check_time(self.pairs, e, sensor, host, scale)
        if age is not None:
            self.age.append(age)
            self.estimated += 1

    def report(self):
        raw = {name: dict(min=self.raw_min[i], max=self.raw_max[i], mean=self.raw_sum[i]/self.count)
               for i, name in enumerate(AXES)} if self.count else {}
        return dict(generation=self.generation, imu_samples=self.count, valid_samples=self.valid,
                    producer_valid_samples=self.count-self.flags['producer_invalid'],
                    blocked_by_bias_alone_samples=self.bias_only, raw_axis_counts=raw,
                    scale_known_samples=self.scale_known, clock_estimated_samples=self.estimated,
                    first_index=self.first, last_index=self.last[0] if self.last else None,
                    index_wraps=self.wraps, sample_index_gaps=self.missing,
                    max_missing_run=self.longest_gap, metadata_conflict=self.conflict,
                    last_sensor_info=dict(zip(META, self.info)) if self.info else None,
                    quality_counts={name:self.flags[name] for name in FLAGS.values()},
                    clipped_samples=self.flags['clipped'],
                    clipped_axes={name:self.clipped[name] for name in AXES},
                    sensor_interval=percentiles(self.sensor_dt), host_rx_interval=percentiles(self.host_dt),
                    host_rx_minus_estimate=percentiles(self.age),
                    negative_rx_minus_estimate=sum(v < 0 for v in self.age))


def report(path, known_bias=None):
    fingerprint = sha(path)
    serial = audit(path)
    require(serial.get('raw_chunks_available'), 'full bridge log required')
    sessions = {key(s): Session(s['generation']) for s in serial['sessions']}
    # Probe logs all rx_frame records for one read before emitting observer events.
    pending = deque()
    wire_count = metadata_count = 0
    candidate = None
    with path.open(encoding='utf-8-sig') as stream:
        for line, raw in enumerate(stream, 1):
            e = json.loads(raw)
            name = e['event']
            try:
                if name in ('rx_bytes', 'opened', 'disconnected'):
                    pending.clear()
                    if name != 'rx_bytes':
                        candidate = None
                elif name == 'tx_frame':
                    frame = Frame.decode(bytes.fromhex(e['hex']))
                    if frame.kind == SET_SESSION:
                        candidate = uint(e['generation'], 64), frame.sid
                elif name == 'rx_frame' and e['type'] == HELLO:
                    candidate = None
                elif name == 'rx_frame' and e['type'] in (IMU, SENSOR_INFO):
                    pending.append((candidate, Frame.decode(bytes.fromhex(e['hex']))))
                    wire_count += e['type'] == IMU
                elif name == 'time_pair':
                    require(type(e['accepted']) is bool, 'invalid TIME acceptance')
                    if e['accepted']:
                        sessions[key(e)].pairs.append(e)
                    elif e.get('code') == 5:  # ClockRegression invalidates the model immediately.
                        sessions[key(e)].pairs.clear()
                elif name in ('imu_sample', 'sensor_info'):
                    session = sessions[key(e)]
                    kind = IMU if name == 'imu_sample' else SENSOR_INFO
                    while pending:
                        owner, frame = pending.popleft()
                        if frame.kind == kind and frame.sid == e['session_id']:
                            require(owner == key(e), 'wrong generation for wire frame')
                            break
                    else:
                        raise ValueError('no matching frame in this read')
                    if kind == IMU:
                        session.sample(e, frame)
                    else:
                        info = struct.unpack('<HHBBBB', frame.payload)
                        require(tuple(uint(e[k], 16 if i < 2 else 8) for i, k in enumerate(META)) == info,
                                'wire sensor_info mismatch')
                        session.metadata(info)
                        metadata_count += 1
                elif name == 'summary':
                    summary = e
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                raise ValueError(f'line {line}: {error}') from error
    require(fingerprint == sha(path), 'log changed during audit')
    rows = [s.report() for s in sessions.values()]
    fields = ('imu_samples', 'valid_samples', 'clock_estimated_samples', 'scale_known_samples',
              'clipped_samples', 'sample_index_gaps')
    totals = {k:sum(s[k] for s in rows) for k in fields}
    for k, value in dict(totals, metadata_frames=metadata_count).items():
        require(type(summary.get(k)) is int and summary[k] == value, f'{k} count mismatch')
    require(totals['imu_samples'] > 0, 'no IMU samples to verify')
    bias = sum(s['quality_counts']['known_bias'] for s in rows)
    require(bias in (0, totals['imu_samples']), 'known bias policy changed within trace')
    if known_bias is not None:
        require(bias == known_bias*totals['imu_samples'], 'unexpected known bias policy')
    for k in ('producer_valid_samples', 'blocked_by_bias_alone_samples'):
        totals[k] = sum(s[k] for s in rows)
    sources = [Path(__file__), Path(__file__).with_name('j06_protocol.py'), Path(__file__).with_name('j06_serial.py')]
    return dict(log_sha256=fingerprint, source_sha256={p.name:sha(p) for p in sources},
                expected_known_bias=known_bias, sessions=rows, parser_errors=serial['parser_errors'],
                totals=dict(totals, known_bias_samples=bias, wire_imu=wire_count,
                            unpublished_wire_imu=wire_count-totals['imu_samples']),
                note='Counts describe logged samples, not calibration. KnownBias is a host policy. '
                     'Intervals are nearest-rank microseconds. Signed age uses an estimated host timestamp.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('log', type=Path)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--known-bias', type=int, choices=(0, 1), help='require this host policy for all samples')
    opts = cli.parse_args()
    result = report(opts.log, opts.known_bias)
    with opts.out.open('x', encoding='utf8') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps(result['totals']))
