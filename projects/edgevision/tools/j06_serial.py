#!/usr/bin/env python3
"""J06-C1 wire v1. Offline mcu_bridge_probe JSONL verification and Linux PTY replay.

python3 -B tools/j06_serial.py audit --log raw.jsonl --out <new-directory>
python3 -B tools/j06_serial.py selftest --probe /path/to/mcu_bridge_probe --out <new-directory>

The probe runs only against generated PTYs. A passing audit means the logged
frames and accounting agree. It does not identify a device or qualify a board.
"""
import argparse
from collections import Counter, deque
import hashlib
import json
import math
from pathlib import Path
import platform
import struct
import sys
import time

from j06_protocol import ACK, HELLO, SET_SESSION, TIME_REQUEST, TIME_RESPONSE, Frame, Parser


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ranks(samples):
    values = sorted(samples)
    return {'n': len(values), **{f'p{p}_us': values[math.ceil(len(values) * p / 100) - 1] if values else 'NA'
                                for p in (50, 95, 99)}}


def audit(path):
    """Replay bridge traces or the older, frame-only mcu_handshake_probe log."""
    parser = Parser()
    decoded = deque()
    responses = deque()
    requests = {}
    seen = set()
    last_t2 = {}
    pairs, handshakes, firmware = [], [], []
    counts = Counter()
    candidate = active = summary = None
    hello_seen = acked = False
    opened_ms = generation = None
    hello_ms = None
    sessions = []
    current = None
    legacy = clock_mode = False
    with path.open('r', encoding='utf-8-sig') as stream:
        for line, raw in enumerate(stream, 1):
            try:
                event = json.loads(raw)
                name = event['event']
                require(summary is None, 'records after summary')
                if line == 1:
                    legacy = name == 'opened' and 'baud' in event and 'ms' not in event
                if legacy:
                    name = {'tx': 'tx_frame', 'rx': 'rx_frame'}.get(name, name)
                if name in ('opened', 'disconnected'):
                    require(not decoded, 'parsed frame missing from rx_frame log')
                    parser.reset()
                    candidate = active = None
                    current = hello_ms = None
                    hello_seen = acked = False
                    opened_ms = event.get('ms') if name == 'opened' else None
                    counts[name] += 1
                elif name == 'rx_bytes':
                    require(not decoded, 'rx_frame records missing for previous read')
                    chunk = bytes.fromhex(event['hex'])
                    require(0 < len(chunk) <= 512, 'invalid read size')
                    decoded.extend(parser.feed(chunk, event['ms']))
                elif name == 'tx_frame':
                    frame = Frame.decode(bytes.fromhex(event['hex']))
                    counts['tx_frames'] += 1
                    if frame.kind == SET_SESSION:
                        require(hello_seen and frame.seq == 0 and frame.sid != 0, 'invalid SET_SESSION')
                        if candidate:
                            require(candidate == frame, 'SET_SESSION retry changed')
                            counts['retries'] += 1
                        candidate = frame
                        generation = event.get('generation') if legacy else event['generation']
                    elif frame.kind == TIME_REQUEST:
                        require(active == (event['generation'], frame.sid), 'inactive TIME_REQUEST')
                        key = (*active, struct.unpack('<I', frame.payload)[0])
                        require(key not in seen, 'duplicate request_id')
                        seen.add(key)
                        requests[key] = (frame.timestamp_us, event.get('ms'))
                        counts['time_requests'] += 1
                elif name == 'rx_frame':
                    frame = Frame.decode(bytes.fromhex(event['hex']))
                    if legacy:
                        require(event['payload_length'] == len(frame.payload), 'payload length mismatch')
                    else:
                        require(decoded and decoded.popleft() == frame, 'rx_frame disagrees with rx_bytes')
                    require((event['type'], event['session_id'], event['sequence']) ==
                            (frame.kind, frame.sid, frame.seq), 'rx_frame header mismatch')
                    counts['rx_frames'] += 1
                    if frame.kind == HELLO:
                        require(frame.sid == 0, 'HELLO with session')
                        major, minor, capabilities = struct.unpack('<HHI', frame.payload)
                        firmware.append(dict(major=major, minor=minor, capability_bits=capabilities))
                        # v1 has no boot_id. Each HELLO invalidates any earlier session.
                        candidate = active = None
                        current = None
                        hello_ms = event.get('ms')
                        hello_seen, acked = True, False
                    elif frame.kind == ACK:
                        kind, status, seq = struct.unpack('<BBI', frame.payload)
                        if kind == SET_SESSION:
                            if candidate is None or frame.sid != candidate.sid:
                                counts['stale_ack'] += 1
                            elif seq != 0 or status != 0:
                                counts['wrong_ack'] += 1
                            elif acked:
                                counts['duplicate_ack'] += 1
                            else:
                                acked = True
                    elif frame.kind == TIME_RESPONSE:
                        responses.append((frame.sid, *struct.unpack('<IQQ', frame.payload)))
                        counts['time_responses'] += 1
                elif name == 'handshake_ok':
                    require(candidate is not None and acked and active is None, 'handshake without valid ACK')
                    active = (event['generation'], event['session_id'])
                    if legacy:
                        require(event['code'] == 0 and event['tx_frames'] == counts['tx_frames']
                                and event['rx_frames'] == counts['rx_frames'], 'handshake summary mismatch')
                        generation = event['generation']
                        summary = event
                    require(active == (generation, candidate.sid), 'handshake generation or session mismatch')
                    if handshakes:
                        prev = handshakes[-1]
                        require(generation > prev['generation'] and candidate.sid != prev['session_id'],
                                'reused generation or session')
                    handshakes.append(dict(generation=generation, session_id=candidate.sid,
                                           ms=event.get('ms', event.get('elapsed_ms')),
                                           open_to_ack_ms=event['ms'] - opened_ms if opened_ms is not None else 'NA'))
                    if not legacy:
                        require(hello_ms is not None and hello_ms <= event['ms'], 'invalid HELLO time')
                        current = dict(generation=generation, session_id=candidate.sid, hello_ms=hello_ms,
                                       hello_to_ack_ms=event['ms'] - hello_ms, accepted_pairs=0,
                                       first_associated_ms=None, imu_samples=0, valid_samples=0,
                                       estimated_samples=0, first_estimate_after_pairs=None)
                        sessions.append(current)
                    opened_ms = None
                    hello_seen = False
                elif name == 'clock_status':
                    clock_mode = True
                    if event.get('associated'):
                        require(current and event['generation'] == current['generation'],
                                'clock associated outside current session')
                        require(current['accepted_pairs'] >= 3, 'clock associated before three fresh pairs')
                        if current['first_associated_ms'] is None:
                            current['first_associated_ms'] = event['ms']
                elif name == 'imu_sample':
                    require(active == (event['generation'], event['session_id']), 'stale IMU session')
                    current['imu_samples'] += 1
                    current['valid_samples'] += int(event['valid'])
                    if event['estimated_host_sample_ns'] is not None:
                        require(current['accepted_pairs'] >= 3, 'IMU time before three fresh pairs')
                        if not current['estimated_samples']:
                            current['first_estimate_after_pairs'] = current['accepted_pairs']
                        current['estimated_samples'] += 1
                elif name == 'time_pair':
                    clock_mode = True
                    sid, rid = event['session_id'], event['request_id']
                    t2, t3 = event['t2_us'], event['t3_us']
                    require(responses and responses.popleft() == (sid, rid, t2, t3), 'response payload mismatch')
                    if not event['accepted']:
                        counts['time_rejected'] += 1
                        continue
                    key = (event['generation'], sid, rid)
                    require(active == key[:2] and key in requests, 'stale, duplicate or unknown accepted response')
                    t1, _ = requests.pop(key)
                    t4 = event['t4_us']
                    elapsed, service = t4 - t1, t3 - t2
                    net = elapsed - service
                    require(t2 >= last_t2.get(active, 0), 'MCU receive time regressed in session')
                    last_t2[active] = t2
                    require(event.get('code', 0) == 0, 'accepted pair has rejection code')
                    require(event['t1_us'] == t1 and 0 <= service <= elapsed < 500000, 'invalid timestamps')
                    require(event['rtt_us'] == net and net <= 50000, 'invalid adjusted RTT')
                    current['accepted_pairs'] += 1
                    pairs.append(dict(generation=key[0], session_id=sid, request_id=rid,
                                      t1_us=t1, t2_us=t2, t3_us=t3, t4_us=t4,
                                      host_roundtrip_us=elapsed, mcu_service_us=service, adjusted_rtt_us=net))
                elif name == 'summary':
                    summary = event
            except (ValueError, KeyError, TypeError, struct.error) as error:
                raise ValueError(f'line {line}: {error}') from error
    require(summary is not None, 'missing probe summary')
    require(not decoded, 'unlogged rx_frame at end of file')
    require(handshakes, 'no confirmed handshake')
    if legacy:
        return dict(trace='mcu_handshake_probe', counts=dict(counts), handshakes=handshakes,
                    firmware_hello=firmware, raw_chunks_available=False, host_roundtrip=ranks([]))
    require(summary['handshakes'] == len(handshakes), 'handshake count mismatch')
    require(summary['rx_frames'] == counts['rx_frames'], 'RX count mismatch')
    require(summary['opens'] == counts['opened'] and summary['disconnects'] == counts['disconnected'],
            'open or disconnect count mismatch')
    require(summary['time_pairs_accepted'] == len(pairs) and
            summary['time_pairs_rejected'] == counts['time_rejected'], 'TIME pair count mismatch')
    if clock_mode:
        require(not responses, 'unlogged TIME_RESPONSE in clock mode')
    require(0 <= summary['time_timeouts'] <= counts['time_requests'] - len(pairs),
            'TIME timeout count inconsistent with requests')
    for key, field in [('imu_samples', 'imu_samples'), ('valid_samples', 'valid_samples'),
                       ('clock_estimated_samples', 'estimated_samples')]:
        if key in summary:
            require(summary[key] == sum(s[field] for s in sessions), key + ' count mismatch')
    # Unaccepted includes requests superseded by a new session before timeout.
    unaccepted = [dict(generation=g, session_id=sid, request_id=rid, ms=ms)
                  for (g, sid, rid), (_, ms) in requests.items()]
    return dict(trace='mcu_bridge_probe', counts=dict(counts), parser_errors=dict(parser.errors),
                sessions=sessions, unaccepted_requests=unaccepted,
                firmware_hello=firmware, raw_chunks_available=True,
                handshakes=handshakes, time_requests=counts['time_requests'], time_accepted=len(pairs),
                time_rejected=counts['time_rejected'], time_timeouts=summary['time_timeouts'],
                host_roundtrip=ranks(p['host_roundtrip_us'] for p in pairs),
                adjusted_rtt=ranks(p['adjusted_rtt_us'] for p in pairs), accepted_pairs=pairs)


def verify_simulation(report):
    """A successful child exit alone cannot establish that all faults were exercised."""
    for key in ('crc', 'version', 'length', 'partial_timeout'):
        require(report['parser_errors'].get(key, 0) >= 1, 'missing injected ' + key)
    for key in ('retries', 'stale_ack', 'wrong_ack', 'duplicate_ack', 'disconnected'):
        require(report['counts'].get(key, 0) >= 1, 'missing injected ' + key)
    require(report['time_requests'] == report['time_accepted'] == 5 and not report['time_rejected'],
            'expected exactly five simulated TIME exchanges')
    require([r['session_id'] for r in report['handshakes']] == report['simulation']['sessions'],
            'unexpected PTY sessions')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(65536), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subs = parser.add_subparsers(dest='command', required=True)
    offline = subs.add_parser('audit', help='read an existing mcu_bridge_probe JSONL trace')
    sim = subs.add_parser('selftest', help='Linux PTY simulation only')
    offline.add_argument('--log', type=Path, required=True)
    sim.add_argument('--probe', type=Path, required=True)
    for cmd in (offline, sim):
        cmd.add_argument('--out', type=Path, required=True, help='new evidence directory')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    simulated = args.command == 'selftest'
    log = args.out / 'probe.jsonl' if simulated else args.log
    report = dict(mode='PTY_SIMULATION' if simulated else 'OFFLINE_AUDIT', protocol='edge_protocol wire v1',
                  argv=sys.argv, python=platform.python_version(), system=platform.system(),
                  start_ns=time.monotonic_ns(), percentiles='nearest rank of accepted TIME pairs only',
                  host_roundtrip_definition='host monotonic t4 - t1 (us), including host queueing and MCU service',
                  adjusted_rtt_definition='(t4 - t1) - (t3 - t2) (us)')
    try:
        files = [Path(__file__), Path(__file__).with_name('j06_protocol.py')]
        if simulated:
            from j06_pty import simulate
            files.extend([args.probe, Path(__file__).with_name('j06_pty.py')])
        report['source_sha256'] = {path.name: sha(path) for path in files}
        if simulated:
            report['simulation'] = simulate(args.probe, args.out)
        report.update(audit(log))
        if simulated:
            verify_simulation(report)
        report.update(status='PASS', exit_code=0)
    except Exception as error:
        report.update(status='FAIL', exit_code=1, error=f'{type(error).__name__}: {error}')
    if log.is_file():
        report['log_sha256'] = sha(log)
    report['end_ns'] = time.monotonic_ns()
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'accepted_pairs'}))
    return report['exit_code']


if __name__ == '__main__':
    sys.exit(main())
