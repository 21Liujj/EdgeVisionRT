"""Offline comparison of steady timestamp coverage and same-tty lease recovery."""
import argparse
import json
from pathlib import Path

from j06_clock_report import summarize
from j06_holdover import DIGEST, ORDER, settings
from j06_imu_report import report as verify_imu, uint
from j06_serial import audit, ranks, require, sha

LEGACY_DIGEST = '28f6e05fc8a10760a6b3ef6ab1e2d5729d547919ac6dac85e3fc0bc391331bd1'


def gaps(records):
    """A run of missing timestamps after the first estimate is a coverage loss."""
    leading = later = streak = worst = interruptions = 0
    started = False
    for estimated in records:
        if estimated:
            started, streak = True, 0
        elif started:
            interruptions += streak == 0
            later += 1
            streak += 1
            worst = max(worst, streak)
        else:
            leading += 1
    require(started, 'no clock estimate')
    return dict(before=leading, after=later, longest=worst, interruptions=interruptions)


def trial(folder):
    require(not (folder/'failure.json').exists(), 'failed probe run')
    run = json.loads((folder/'run.json').read_text())
    path = folder/'board.jsonl'
    require(run['exit_code'] == 0 and run['log_sha256'] == sha(path), 'incomplete probe')
    raw = audit(path)
    imu = verify_imu(path, 1)
    require(imu['log_sha256'] == run['log_sha256'], 'changed log')
    require(all(f == dict(major=1, minor=11, capability_bits=7)
                for f in raw['firmware_hello']), 'changed firmware')
    seen = {s['generation']:[] for s in raw['sessions']}
    modem = False
    summary = None
    with path.open() as fp:
        for line in fp:
            e = json.loads(line)
            if e['event'] == 'modem_lines':
                modem = e['set_code'] == e['after_code'] == e['after_bits'] == 0
            if e['event'] == 'imu_sample':
                seen[e['generation']].append(e['estimated_host_sample_ns'] is not None)
            if e['event'] == 'summary':
                summary = e
    require(modem and summary and summary['opens'] == 1 and not summary['disconnects']
            and not summary['stopped'], 'unexpected port state')
    windows = []
    prev = None
    require(len(raw['sessions']) == len(imu['sessions']), 'wrong IMU session count')
    for row, w, s in zip(raw['sessions'], summarize(raw), imu['sessions']):
        generation = row['generation']
        pairs = [p for p in raw['accepted_pairs'] if p['generation'] == generation]
        times = [p['t1_us'] for p in pairs]
        require(w['usable_window'] and row['first_estimate_after_pairs'] == 3, 'no usable window')
        require(s['generation'] == generation and len(seen[generation]) == s['imu_samples'],
                'wrong IMU session')
        delta = [b-a for a,b in zip(times,times[1:])]
        w.pop('session_id')
        # Generation follows HELLO, not an assumed boot counter.
        w.update(samples=s['imu_samples'], estimated=s['clock_estimated_samples'],
                 rtt=ranks(p['host_roundtrip_us'] for p in pairs),
                 steady_min_us=min(delta[2:]), steady_max_us=max(delta[2:]),
                 hello_ms=row['hello_ms'], first_index=s['first_index'], last_index=s['last_index'],
                 gap_since_previous_t1_us=None if prev is None else times[0]-prev,
                 **gaps(seen[generation]))
        windows.append(w)
        prev = times[-1]
    return dict(name=folder.name, run=run, windows=windows, imu=imu['totals'],
                tx_bytes=summary['tx_bytes'], elapsed_ms=summary['elapsed_ms'],
                requests=raw['time_requests'], accepted=raw['time_accepted'],
                timeouts=raw['time_timeouts'], rejected=raw['time_rejected'],
                parser_errors=raw['parser_errors'])


def index_distance(start, end):
    # Use the same uint32 forward half-range as the raw IMU audit.
    return (uint(end, 32) - uint(start, 32)) & 0xffffffff


def renewal_gaps(trials):
    """Count unobserved sequence numbers separately at the two HELLO boundaries."""
    gaps_by_trial = {}
    for r in trials:
        if not settings(r['name'])['lease']:
            continue
        a, b = r['windows']
        delta = index_distance(a['last_index'], b['first_index'])
        require(0 < delta < 0x80000000, 'invalid index at lease renewal')
        gaps_by_trial[r['name']] = delta - 1
    return gaps_by_trial


def check_window(w, cfg, end_ms):
    n = uint(w['samples'], 32)
    before, after, longest, interruptions = (
        uint(w[key], 32) for key in ('before', 'after', 'longest', 'interruptions'))
    require(w['accepted'] >= 4 and w['usable_window'] is True and
            0 < w['estimated'] == n-before-after and
            (after == longest == interruptions == 0 or
             1 <= interruptions <= w['estimated'] and
             longest+interruptions-1 <= after <= longest*interruptions),
            'invalid estimate counts')
    intervals = w['first_three_intervals_us']
    require(len(intervals) == 3 and all(abs(dt-cfg['start']*1000) < 50000
            for dt in intervals[:2]) and
            cfg['steady']*1000-50000 < w['steady_min_us'] <= intervals[2] <=
            w['steady_max_us'] < cfg['steady']*1000+50000, 'cadence mismatch')
    # HELLO, ACK and observed association have millisecond resolution. t1/t4
    # use microseconds, so allow one quantization bin at the endpoints.
    hello = uint(w['hello_ms'], 64)
    ack = uint(w['hello_to_ack_ms'], 64)
    assoc = uint(w['hello_to_assoc_ms'], 64)
    third_rtt = w['first_to_third_us'] - sum(intervals[:2])
    rtt = w['rtt']
    require(rtt['n'] == w['accepted'] and 0 <= rtt['p50_us'] <= rtt['p95_us'] <= rtt['p99_us']
            and 0 <= third_rtt <= rtt['p99_us'], 'invalid RTT or third response time')
    require(ack <= assoc <= end_ms-hello and
            w['first_to_third_us'] <= (assoc-ack+1)*1000 and
            sum(intervals)+(w['accepted']-4)*w['steady_min_us'] <= (end_ms-hello-ack+1)*1000,
            'invalid session timeline')
    span = index_distance(w['first_index'], w['last_index'])
    require(n-1 <= span < 0x80000000, 'invalid IMU span')
    return span+1-n


def compare(trials):
    require(tuple(r['name'] for r in trials) == ORDER and
            len({r['run']['log_sha256'] for r in trials}) == len(ORDER), 'missing or duplicate run')
    require(len({r['run']['probe_sha256'] for r in trials}) == 1 and
            trials[0]['run']['probe_sha256'] in (DIGEST, LEGACY_DIGEST), 'wrong or mixed probes')
    for r in trials:
        cfg = settings(r['name'])
        windows = r['windows']
        require(r['run']['settings'] == cfg and r['run']['exit_code'] == 0, 'wrong settings')
        require(cfg['duration'] <= r['elapsed_ms'] < cfg['duration']+1000, 'short run')
        require(len(windows) == 1+cfg['lease'] and len({w['generation'] for w in windows}) == len(windows),
                'expected session changes')
        require(sum(w['samples'] for w in windows) == r['imu']['imu_samples'] and
                sum(w['estimated'] for w in windows) == r['imu']['clock_estimated_samples'],
                'session count mismatch')
        require(sum(w['accepted'] for w in windows) == r['accepted'] == r['requests'] and
                r['rejected'] == r['timeouts'] == 0, 'unpaired exchange')
        require(windows[0]['gap_since_previous_t1_us'] is None, 'unexpected initial gap')
        if cfg['lease']:
            a, b = windows
            require(a['accepted'] == 6 and 3000000 <= b['gap_since_previous_t1_us'] <=
                    (b['hello_ms']+b['hello_to_assoc_ms']-a['hello_ms']+1)*1000 and
                    b['generation'] == a['generation']+1, 'invalid lease renewal')
            renewal_gaps([r])
        ends = [w['hello_ms'] for w in windows[1:]] + [r['elapsed_ms']]
        gaps_in_sessions = sum(check_window(w, cfg, end) for w, end in zip(windows, ends))
        require(gaps_in_sessions == r['imu']['sample_index_gaps'], 'IMU index gaps mismatch')
    result = {}
    for arm in 'UV':
        rows = [r for r in trials if r['name'].startswith(arm)]
        ws = [r['windows'][0] for r in rows]
        result[arm] = dict(samples_after_first=sum(w['samples']-w['before'] for w in ws),
                           missing=sum(w['after'] for w in ws), worst_run=max(w['longest'] for w in ws),
                           interruptions=sum(w['interruptions'] for w in ws),
                           requests=sum(r['requests'] for r in rows), tx_bytes=sum(r['tx_bytes'] for r in rows),
                           cpu_ms=round(1000*sum(r['run']['user_s']+r['run']['system_s'] for r in rows), 3),
                           peak_kib=max(r['run']['peak_kib'] for r in rows))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument('--root', type=Path)
    source.add_argument('--verify', type=Path)
    cli.add_argument('--out', type=Path)
    args = cli.parse_args()
    if args.verify and args.out is None:
        result = json.loads(args.verify.read_text())
        require(result['groups'] == compare(result['trials']), 'summary mismatch')
        if ('renewal_index_gaps' in result or
                result['trials'][0]['run']['probe_sha256'] != LEGACY_DIGEST):
            require(result.get('renewal_index_gaps') == renewal_gaps(result['trials']),
                    'renewal index gaps mismatch')
    elif args.root and args.out:
        trials = [trial(args.root/name) for name in ORDER]
        result = dict(trials=trials, groups=compare(trials), renewal_index_gaps=renewal_gaps(trials))
        with args.out.open('x', encoding='utf-8') as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write('\n')
    else:
        cli.error('use --root DIR --out NEW.json or --verify REPORT')
    print(json.dumps(dict(result['groups'], renewal_index_gaps=renewal_gaps(result['trials']))))
