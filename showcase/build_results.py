"""Check the 2026-12-30 public cards. Pass --write to regenerate results.js."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / 'projects/edgevision'
sys.path.insert(0, str(PROJECT / 'tools'))
import j04_continuity
import j06_reopen


def read(name):
    return json.loads((PROJECT / 'evidence/2026-12-30' / (name + '.json')).read_bytes())


def bottles():
    data = read('j04-continuity')
    j04_continuity.verify(data)
    summary = data['summary']
    variants = []
    for name in ('weak10', 'repeat10', 'union10'):
        row = summary['variants'][name]
        variants.append(dict(added=row['added'], jumps=row['adjacent_jumps'],
                             adjacent=row['added'] - row['runs']))
    return dict(clips=len(data['clips']), frames=summary['frames'], strong=summary['strong_frames'],
                variants=variants)


def reopen():
    data = read('j06-reopen')
    groups = j06_reopen.verify(data)
    errors = [(r['name'], r['before_first_frame'].get('crc')) for r in data['trials'] if r['parser_errors']]
    if errors != [('B3', 1)]:
        raise ValueError('update the startup CRC note')
    metrics = []
    for field in ('hello_to_assoc_ms', 'first_to_third_us', 'missing_before_first'):
        metrics.append([[r[field] for r in data['trials'] if r['name'].startswith(arm)] for arm in 'AB'])
    return dict(metrics=metrics, requests=sum(g['accepted'] for g in groups.values()),
                tx=[groups[arm]['tx_bytes'] for arm in 'AB'])


def clearance():
    data, original = read('j14-jetson'), read('j14-clearance')
    if data != dict(original, mcap=None) or data['mode'] != 'OFFLINE_REPLAY':
        raise ValueError('J14 rerun differs from the audited clip')
    box, mask = data['observations']
    if (dict(box, geometry='mask') != mask or box['geometry'] != 'box' or
            data['task'] != dict(status='UNKNOWN', reason='MISSING_TASK_EVIDENCE') or
            box['clearance'] != 'VISIBLE_HANDS_CLEAR_UNCONFIRMED' or box['owner'] != 'h3' or
            box['reliable_ids'] != ['h6'] or data['criteria']['min_valid_points'] != 5):
        raise ValueError('review the hand identities and task state before publishing')
    near, weak, missing, lost, gap, far = box['segments']
    if (near['gap_px'] != [0, 0] or near['frames'][0] != box['place_frame'] or
            weak['visible'] != lost['visible'] or weak['visible'] != ['h3'] or missing['visible'] or
            gap['visible'] or far['frames'] != box['window'] or far['reliable'] != ['h6']):
        raise ValueError('unexpected hand trace')
    return dict(frames=data['frames'], near=near['frames'], weak=[weak['frames'][0], lost['frames'][0]],
                points=[weak['owner_points'][0], lost['owner_points'][0]], window=box['window'],
                gap=far['gap_px'][0])


def host():
    from statistics import median
    import hashlib
    rows = []
    for key in ('base', 'goal', 'slim'):
        run = read('j10-host/' + key)
        report = read('j10-host/' + key + '-score')
        digest = hashlib.sha256((PROJECT / ('evidence/2026-12-30/j10-host/' + key + '.json')).read_bytes()).hexdigest()
        if (run['variant'] != key or report['host_run']['run_sha256'] != digest or
                report['inputs_sha256'] != run['inputs_sha256'] or report['tasks'] != 130 or
                report['groups'] != 28 or report['verified_jpegs'] != 77):
            raise ValueError('mismatched scoring provenance')
        metric = report['methods']['host']
        if metric['positives'] != 21 or metric['negatives'] != 109:
            raise ValueError('changed completion counts')
        rows.append({k: metric[k] for k in ('correct', 'answered', 'tp', 'fp')})
    cache = read('j10-host/cache')
    base = read('j10-host/base')
    if (cache['inputs_sha256'] != base['inputs_sha256'] or
            any(read('j10-host/' + key)['inputs_sha256'] != base['inputs_sha256'] for key in ('slim', 'goal')) or
            [x['cache'] for x in cache['trials']] != [False, True, True, False, False, True] or
            any(x['predictions_sha256'] != base['predictions_sha256'] or x['hits'] != 53 * x['cache']
                for x in cache['trials'])):
        raise ValueError('review cache results')
    times = [median(r['requests']['total_ms'] for r in cache['trials'] if r['cache'] == state)
             for state in (False, True)]
    j04 = read('j04-host-holdout')['results']['aggregate']
    if j04['ranked']['added'] != j04['score']['added'] or j04['base']['frames'] != 2151:
        raise ValueError('changed proposal budget or sample')
    return dict(variants=rows, times=times, hits=[j04[k]['hits'] for k in ('base','weak10','score','ranked')])


def build():
    # Only aggregate numbers and fixed keys. No raw images, session IDs, logs or private paths.
    out = dict(bottles=bottles(), reopen=reopen(), clearance=clearance(), host=host())
    return 'const trials = ' + json.dumps(out, allow_nan=False, indent=2) + ';\n'


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--write', action='store_true')
    args = cli.parse_args()
    dest = HERE / 'results.js'
    expected = build()
    if args.write:
        dest.write_bytes(expected.encode())
    if dest.read_text(encoding='utf-8') != expected:
        cli.error('stale results.js, review the published evidence and run with --write')
    print('J04, J06, J10, J11 and J14 public cards match the evidence')
