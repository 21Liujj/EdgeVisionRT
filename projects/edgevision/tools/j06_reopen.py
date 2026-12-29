"""Recompute the interleaved F407 host reopen experiment. Never opens a tty."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from j06_clock_report import summarize
from j06_imu_report import report as imu_report
from j06_protocol import HELLO, Parser
from j06_serial import audit, require, sha

ORDER = ('A1', 'B1', 'B2', 'A2', 'A3', 'B3')
PROBE = '43c36d2ebce74170cb76effee23aa08172093b8a11a9163d9463dcfdc2592587'


def read_trial(root, name):
    folder = root/name
    path = folder/'board.jsonl'
    require((folder/'exit-code').read_text().strip() == '0', 'probe failed')
    fingerprint = sha(path)
    raw = audit(path)
    imu = imu_report(path, 1)
    require(len(raw['sessions']) == len(raw['firmware_hello']) == 1, 'not a single startup')
    session, = raw['sessions']
    window, = summarize(raw)
    require(window['usable_window'] and session['first_estimate_after_pairs'] == 3,
            'missing association or estimate after third pair')
    # Summarize measured sample availability rather than assuming every pair
    # remains within the rolling 3 s window for the rest of the run.
    missing_before = 0
    startup = Parser()
    prefix_errors = None
    first = modem = summary = None
    with path.open(encoding='utf8') as stream:
        for line in stream:
            e = json.loads(line)
            if e['event'] == 'rx_bytes' and prefix_errors is None:
                # Split at the first valid frame, even when noise, a previous
                # partial frame and a good HELLO are in one OS read.
                for octet in bytes.fromhex(e['hex']):
                    frames = startup.feed(bytes([octet]), e['ms'])
                    if frames:
                        require(frames[0].kind == HELLO, 'unexpected first frame')
                        prefix_errors = dict(startup.errors)
                        break
            elif e['event'] == 'modem_lines':
                require(modem is None and e['set_code'] == e['after_code'] == e['after_bits'] == 0,
                        'unexpected modem policy')
                modem = e['ms']
            elif e['event'] == 'opened':
                require(modem is not None and 0 <= modem <= e['ms'], 'missing modem readback')
            elif e['event'] == 'imu_sample' and first is None:
                if e['estimated_host_sample_ns'] is None:
                    missing_before += 1
                else:
                    first = e['host_rx_mono_ns']
            elif e['event'] == 'summary':
                summary = e
    require(sha(path) == fingerprint == imu['log_sha256'], 'trace changed')
    require(first is not None and not summary['stopped'], 'interrupted or no estimate')
    timing = {k:window[k] for k in ('hello_to_ack_ms', 'hello_to_assoc_ms', 'first_to_third_us',
                                    'first_three_intervals_us')}
    elapsed = first - 1000*raw['accepted_pairs'][0]['t1_us']
    row = dict(name=name, log_sha256=fingerprint, firmware=raw['firmware_hello'][0],
               before_first_frame=prefix_errors,
               parser_errors=raw['parser_errors'], requests=raw['time_requests'],
               accepted=raw['time_accepted'], timeouts=raw['time_timeouts'], rejected=raw['time_rejected'],
               rtt_us=raw['host_roundtrip'], open_to_ack_ms=raw['handshakes'][0]['open_to_ack_ms'],
               first_request_to_estimated_rx_ns=elapsed, missing_before_first=missing_before,
               imu=imu['totals'], **timing)
    row.update({k:summary[k] for k in ('elapsed_ms', 'opens', 'disconnects', 'handshakes',
                                        'rx_frames', 'tx_bytes')})
    if name != 'link':
        row['resources'] = json.loads((folder/'resources.json').read_text())
    return row


def validate(row):
    name = row['name']
    require(name in (*ORDER, 'link'), 'unknown trial')
    require(row['firmware'] == dict(major=1, minor=11, capability_bits=7), 'different firmware')
    require(row['opens'] == row['handshakes'] == 1 and row['disconnects'] == 0,
            'a reopen trial must not contain a reset or disconnect')
    require(row['parser_errors'] == row['before_first_frame'], 'in-session parsing error')
    require(row['timeouts'] == row['rejected'] == 0 and
            row['requests'] == row['accepted'] == row['rtt_us']['n'] >= 4, 'unclean TIME exchanges')
    require(0 < row['rtt_us']['p50_us'] <= row['rtt_us']['p95_us'] <= row['rtt_us']['p99_us'],
            'RTT quantiles')
    start = 200000 if name.startswith('B') else 1000000
    intervals = row['first_three_intervals_us']
    # Offline grouping guard only, not a latency qualification threshold.
    require(len(intervals) == 3 and all(abs(x-target) < 100000 for x, target
            in zip(intervals, (start, start, 1000000))), 'unexpected cadence')
    require(0 <= row['hello_to_ack_ms'] <= row['open_to_ack_ms'] and
            sum(intervals[:2]) <= row['first_to_third_us'] <= row['first_request_to_estimated_rx_ns']/1000
            and row['hello_to_assoc_ms']*1000+1000 >= row['first_to_third_us'], 'clock endpoints')
    target = 300000 if name == 'link' else 45000
    require(target <= row['elapsed_ms'] < target+1000, 'duration')
    imu = row['imu']
    require(all(type(v) is int and v >= 0 for v in imu.values()), 'IMU counts')
    n = imu['imu_samples']
    require(0 < imu['clock_estimated_samples'] <= n-row['missing_before_first'] <= n
            and n == imu['known_bias_samples'] == imu['wire_imu']
            and imu['valid_samples'] == imu['unpublished_wire_imu'] == 0, 'IMU accounting')
    if name != 'link':
        res = row['resources']
        require(all(math.isfinite(v) and v >= 0 for v in res.values()) and
                45 <= res['elapsed_s'] < 46 and res['max_rss_kib'] > 0, 'resource accounting')


def aggregate(rows):
    require(tuple(r['name'] for r in rows) == ORDER, 'wrong order or missing run')
    require(len({r['log_sha256'] for r in rows}) == len(ORDER), 'duplicate log')
    for r in rows:
        validate(r)
    result = {}
    for arm in 'AB':
        group = [r for r in rows if r['name'].startswith(arm)]
        totals = {k:sum(r['imu'][k] for r in group) for k in group[0]['imu']}
        stats = {k:median(r[k] for r in group) for k in ('hello_to_ack_ms', 'hello_to_assoc_ms',
                 'first_to_third_us', 'first_request_to_estimated_rx_ns', 'open_to_ack_ms',
                 'missing_before_first')}
        result[arm] = dict(n=len(group), clean_startups=sum(not r['parser_errors'] for r in group),
                           median=stats, imu=totals,
                           tx_bytes=sum(r['tx_bytes'] for r in group),
                           accepted=sum(r['accepted'] for r in group),
                           cpu_ms=round(1000*sum(r['resources']['user_s']+r['resources']['system_s']
                                                for r in group), 3),
                           peak_kib=max(r['resources']['max_rss_kib'] for r in group))
    return result


def verify(data):
    require(data['scope'] == 'HOST_REOPEN' and data['probe_sha256'] == PROBE, 'wrong scope or probe')
    require(data['link']['name'] == 'link', 'missing link reference')
    validate(data['link'])
    require(data['link']['log_sha256'] not in {r['log_sha256'] for r in data['trials']}, 'reused link')
    require(data['groups'] == aggregate(data['trials']), 'group mismatch')
    return data['groups']


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    choice = cli.add_mutually_exclusive_group(required=True)
    choice.add_argument('--root', type=Path)
    choice.add_argument('--verify', type=Path)
    cli.add_argument('--probe', type=Path)
    cli.add_argument('--out', type=Path)
    args = cli.parse_args()
    if args.root and args.out and args.probe:
        require(sha(args.probe) == PROBE, 'wrong probe')
        trials = [read_trial(args.root/'reopen', name) for name in ORDER]
        result = dict(scope='HOST_REOPEN', probe_sha256=PROBE, link=read_trial(args.root, 'link'),
                      trials=trials, groups=aggregate(trials))
        verify(result)
        with args.out.open('x', encoding='utf8') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write('\n')
    elif args.verify and args.out is None and args.probe is None:
        result = json.loads(args.verify.read_text(encoding='utf8'))
    else:
        cli.error('use --root DIR --probe FILE --out NEW.json or --verify REPORT.json')
    print(json.dumps(verify(result), sort_keys=True))
