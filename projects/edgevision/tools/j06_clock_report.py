"""Summarize a real or simulated mcu_bridge_probe trace without opening the device."""
import argparse
import json
from pathlib import Path

from j06_serial import audit, sha


def summarize(data):
    if not data.get('raw_chunks_available'):
        raise ValueError('A raw bridge trace is required')
    result = []
    for s in data['sessions']:
        pairs = [p for p in data['accepted_pairs'] if
                 (p['generation'], p['session_id']) == (s['generation'], s['session_id'])]
        associated = s['first_associated_ms']
        if len(pairs) != s['accepted_pairs']:
            raise ValueError('session count mismatch')
        result.append(dict(generation=s['generation'], session_id=s['session_id'],
                           hello_to_ack_ms=s['hello_to_ack_ms'],
                           hello_to_assoc_ms=None if associated is None else associated-s['hello_ms'],
                           first_to_third_us=pairs[2]['t4_us']-pairs[0]['t1_us'] if len(pairs) >= 3 else None,
                           first_three_intervals_us=[b['t1_us']-a['t1_us'] for a, b in zip(pairs[:3], pairs[1:4])],
                           accepted=len(pairs), usable_window=len(pairs) >= 4 and associated is not None))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('log', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    report = audit(a.log)
    body = dict(log_sha256=sha(a.log), windows=summarize(report),
                **{k: report[k] for k in ('time_requests', 'time_accepted', 'time_timeouts', 'time_rejected',
                                            'host_roundtrip', 'parser_errors', 'counts')})
    with a.out.open('x') as f:
        json.dump(body, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(body['windows']))
