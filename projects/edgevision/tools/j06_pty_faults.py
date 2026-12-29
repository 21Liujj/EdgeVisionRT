"""Exercise the locked J06 host probe on two private Linux PTYs, or audit its trace.

No hardware path, real reset, firmware or modem control. See docs/j06-pty-faults.md.
"""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

import j06_pty as pty
from j06_clock_report import summarize
from j06_protocol import Frame, IMU, TIME_REQUEST, TIME_RESPONSE
from j06_serial import audit, ranks, require, sha


PROBE = '43c36d2ebce74170cb76effee23aa08172093b8a11a9163d9463dcfdc2592587'
ACCEPTED = (1, 2, 3, 4, 6, 7, 8, 9, 13, 14, 15, 16, 18, 19, 20, 21)
# Request, ClockAssociation::Code, generation index at arrival.
REJECTED = [(5, 1, 1), (6, 2, 1), (10, 4, 1), (12, 2, 1), (17, 1, 2)]


def request(fd, sid, rid):
    frame = pty.receive(fd, TIME_REQUEST)
    require(frame.sid == sid and frame.payload == struct.pack('<I', rid), 'unexpected TIME request')
    stamp = time.monotonic_ns() // 1000
    return Frame(TIME_RESPONSE, rid * 2, sid, stamp, struct.pack('<IQQ', rid, stamp, stamp)).encode()


def block(fd, log, sid, start, delayed=b'', index=0):
    """Four valid requests. Inject the delayed response while the first is pending."""
    for i in range(4):
        rid = start + i
        reply = request(fd, sid, rid)
        sample = Frame(IMU, rid * 2 + 1, sid, time.monotonic_ns() // 1000,
                       struct.pack('<I6hH', index + i, 0, 0, 16384, 0, 0, 0, 1))
        packet = (delayed if i == 0 else b'') + reply + (reply if rid == 6 else b'')
        pty.send(fd, packet + sample.encode())
        observed = pty.wait_event(log, 'imu_sample')
        require(observed['session_id'] == sid and observed['sample_index'] == index + i,
                'lost or stale IMU sample')


def exercise(fd, log):
    pty.wait_event(log, 'opened')
    first = pty.handshake(fd, log)
    block(fd, log, first, 1)
    stale = request(fd, first, 5)
    second = pty.handshake(fd, log, first)  # HELLO while running, request 5 pending
    block(fd, log, second, 6, stale)
    slow = request(fd, second, 10)
    time.sleep(.080)  # delay delivery without inflating the simulated MCU service time
    pty.send(fd, slow)
    request(fd, second, 11)  # intentionally no response
    expired = request(fd, second, 12)
    block(fd, log, second, 13, expired, index=4)
    return second, request(fd, second, 17)


def simulate(probe, out, interval, run):
    require(sys.platform.startswith('linux'), 'Linux PTYs required')
    probe = probe.resolve(strict=True)
    require(probe.is_file() and sha(probe) == PROBE, 'probe SHA-256 mismatch')
    import resource

    trace = out / 'probe.jsonl'
    options = ['--duration-ms', '45000', '--chunk', '5', '--imu', '1', '--clock', '1',
               '--known-bias', '1', '--clock-start-ms', str(interval)]
    run.update(probe_sha256=PROBE, options=options)
    process = None
    with tempfile.TemporaryDirectory(prefix='j06-fault-') as work, pty.terminal() as (next_fd, new_name), \
            trace.open('xb') as stdout, trace.open('rb') as log, (out / 'probe.stderr').open('xb') as err:
        link = Path(work) / 'tty'
        try:
            with pty.terminal() as (fd, name):
                link.symlink_to(name)
                process = subprocess.Popen([str(probe), '--device', str(link), *options],
                                           stdin=subprocess.DEVNULL, stdout=stdout, stderr=err)
                second, stale = exercise(fd, log)
                replacement = Path(work) / 'next'
                replacement.symlink_to(new_name)
                replacement.replace(link)
            pty.wait_event(log, 'disconnected')
            pty.wait_event(log, 'opened')
            third = pty.handshake(next_fd, log, second)
            block(next_fd, log, third, 18, stale)
            process.terminate()  # probe owns SIGTERM and flushes a final summary
            summary = pty.wait_event(log, 'summary')
            require(process.wait(timeout=3) == 0 and summary['stopped'], 'probe did not stop cleanly')
        finally:
            if process is not None:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=3)
                usage = resource.getrusage(resource.RUSAGE_CHILDREN)
                run.update(probe_exit=process.returncode, max_rss_kib=usage.ru_maxrss,
                           user_s=usage.ru_utime, system_s=usage.ru_stime)


def cadence(times, interval):
    gaps = [b - a for a, b in zip(times, times[1:])]
    expected = [interval * 1000, interval * 1000, 1000000]
    require(len(gaps) == 3 and all(abs(g - e) < 100000 for g, e in zip(gaps, expected)),
            'wrong TIME cadence or fourth request')
    return gaps


def analyze(path, interval):
    fingerprint = sha(path)
    data = audit(path)
    require(data['time_requests'] == 21 and data['time_accepted'] == 16
            and data['time_rejected'] == 5 and data['time_timeouts'] == 2, 'TIME accounting')
    require(tuple(p['request_id'] for p in data['accepted_pairs']) == ACCEPTED, 'wrong accepted IDs')
    sessions = data['sessions']
    require([s['accepted_pairs'] for s in sessions] == [4, 8, 4] and
            all(s['first_estimate_after_pairs'] == 3 for s in sessions), 'incomplete generations')
    generations = [s['generation'] for s in sessions]
    windows = summarize(data)
    for w in windows:
        require(w['usable_window'], 'no observed association')
        w.pop('session_id')
        w['host_roundtrip'] = ranks(p['host_roundtrip_us'] for p in data['accepted_pairs']
                                    if p['generation'] == w['generation'])

    sent, received, rejected, samples = {}, [], [], []
    transport, status = [], []
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            e = json.loads(line)
            kind = e['event']
            if kind in ('opened', 'disconnected', 'handshake_ok'):
                transport.append((kind, e['ms']))
            elif kind == 'tx_frame':
                frame = Frame.decode(bytes.fromhex(e['hex']))
                if frame.kind == TIME_REQUEST:
                    rid, = struct.unpack('<I', frame.payload)
                    expected = sessions[0 if rid <= 5 else 1 if rid <= 17 else 2]
                    require(rid == len(sent) + 1 and frame.sid == expected['session_id'],
                            'request order or session')
                    sent[rid] = frame
            elif kind == 'rx_frame' and e['type'] == TIME_RESPONSE:
                received.append(e['hex'])
            elif kind == 'time_pair' and not e['accepted']:
                rid, code = e['request_id'], e['code']
                require(e['session_id'] == sent[rid].sid and not isinstance(code, bool),
                        'rejection session or code')
                rejected.append((rid, code, generations.index(e['generation'])))
                require(len(sent) == {5: 6, 6: 6, 10: 10, 12: 13, 17: 18}[rid], 'wrong fault phase')
                if rid == 10:
                    require(50000 < e['rtt_us'] == e['t4_us'] - sent[rid].timestamp_us < 500000,
                            'delay outside excess RTT range')
                if rid == 12:
                    require(e['t4_us'] - sent[rid].timestamp_us >= 500000, 'late reply did not expire')
            elif kind == 'imu_sample':
                idx = generations.index(e['generation'])
                samples.append((idx, e['sample_index'], e['estimated_host_sample_ns'] is not None))
            elif kind == 'clock_status' and e['generation'] == generations[1]:
                status.append((len(sent), e['associated']))
            elif kind == 'summary':
                require(e['stopped'] is True, 'probe duration expired')
    require(sha(path) == fingerprint, 'trace changed during audit')
    require(rejected == REJECTED, 'wrong rejected IDs, codes or generations')
    require(received[5] == received[6], 'response 6 is not a byte-identical duplicate')
    require(samples == [(g, i, i % 4 >= 2) for g, n in enumerate((4, 8, 4)) for i in range(n)],
            'premature or missing IMU estimates')
    require((12, False) in status and (15, True) in status and not any(
        12 <= rid < 15 and valid for rid, valid in status), 'clock expiry or recovery')
    require([k for k, ms in transport] == ['opened', 'handshake_ok', 'handshake_ok', 'disconnected',
                                          'opened', 'handshake_ok'], 'wrong reopen sequence')
    for start in (1, 6, 13, 18):
        cadence([sent[i].timestamp_us for i in range(start, start + 4)], 1000 if start == 13 else interval)
    return dict(log_sha256=fingerprint, windows=windows, parser_errors=data['parser_errors'],
                requests=21, accepted=16, timeouts=2, rejected=5,
                rejected_id_code=[(rid, code) for rid, code, _ in rejected],
                missing_ids=[e['request_id'] for e in data['unaccepted_requests']],
                post_expiry_first_to_third_us=data['accepted_pairs'][10]['t4_us'] - sent[13].timestamp_us,
                disconnect_to_open_ms=transport[4][1] - transport[3][1],
                reopen_to_ack_ms=transport[5][1] - transport[4][1],
                imu_samples=len(samples), estimates=sum(s[2] for s in samples))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    src = cli.add_mutually_exclusive_group(required=True)
    src.add_argument('--probe', type=Path)
    src.add_argument('--log', type=Path)
    cli.add_argument('--clock-start-ms', type=int, choices=(200, 1000), required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.log or args.out / 'probe.jsonl'
    run = dict(mode='PTY_SIMULATION' if args.probe else 'OFFLINE_AUDIT', clock_start_ms=args.clock_start_ms,
               start_unix_ns=time.time_ns(), start_mono_ns=time.monotonic_ns(), status='FAIL')
    try:
        run['source_sha256'] = {name: sha(Path(__file__).with_name(name)) for name in
                                ('j06_pty_faults.py', 'j06_pty.py', 'j06_protocol.py',
                                 'j06_serial.py', 'j06_clock_report.py')}
        if args.probe:
            simulate(args.probe, args.out, args.clock_start_ms, run)
        run.update(analyze(path, args.clock_start_ms), status='PASS')
    except Exception as exc:
        run['error'] = f'{type(exc).__name__}: {exc}'
        if path.is_file():
            run['log_sha256'] = sha(path)
    run.update(end_mono_ns=time.monotonic_ns(), end_unix_ns=time.time_ns())
    with (args.out / 'report.json').open('x', encoding='utf-8') as dst:
        json.dump(run, dst, indent=2, allow_nan=False)
        dst.write('\n')
    print(json.dumps(run))
    return int(run['status'] != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
