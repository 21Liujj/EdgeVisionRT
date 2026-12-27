"""Compare last-frame and six-frame DROID rating runs, joined by exact sample IDs.

Rows and derived pairs share source trajectories. These are descriptive counts,
not independent trials. No network, inference, or binary reward conversion.
"""
import argparse
from collections import defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
from types import SimpleNamespace

import j13_ratings as ratings


VIEWS = ('last', 'six')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(root, layout):
    hashes = {}

    def read(name):
        data = (root / name).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        return data

    def records(name):
        rows = [json.loads(raw, object_pairs_hook=ratings.unique_fields) for raw in read(name).splitlines()]
        indexed = {}
        for row in rows:
            sid = row.get('sample_id') if isinstance(row, dict) else None
            require(isinstance(sid, str) and sid.strip() and sid not in indexed, f'{name}: bad or duplicate ID')
            indexed[sid] = row
        return indexed

    src = records('source.jsonl')
    ref = ratings.index_rows(records('reference.jsonl').values(), 'reward')
    blind = records('blind/inputs.jsonl')
    pred = ratings.index_rows(records('jetson/predictions.jsonl').values(), 'prediction')
    audit = records('jetson/audit.jsonl')
    run = json.loads(read('jetson/run.json'), object_pairs_hook=ratings.unique_fields)
    require(src.keys() == ref.keys() == blind.keys() == pred.keys() == audit.keys(), f'{layout}: ID mismatch')
    require(isinstance(run, dict) and run.get('layout') == layout and type(run.get('samples')) is int
            and run['samples'] == len(src) and run.get('inputs_sha256') == hashes['blind/inputs.jsonl'],
            f'{layout}: inconsistent run or blind manifest')
    verified = {'videos': 0, 'images': 0}
    for sid, s in src.items():
        b, a = blind[sid], audit[sid]
        for key in ('task', 'group'):
            require(isinstance(s.get(key), str) and s[key].strip(), f'{sid}: invalid {key}')
        for key in ('video_sha256', 'image_sha256'):
            require(isinstance(s.get(key), str) and re.fullmatch('[a-f0-9]{64}', s[key]), f'{sid}: invalid {key}')
        require(type(s.get('reward')) is int and s['reward'] == ref[sid], f'{sid}: conflicting reward')
        require(b == dict(sample_id=sid, layout=layout, task=s['task'], image_sha256=s['image_sha256'])
                and a.get('image') == s['image_sha256'], f'{sid}: blind input or audit mismatch')
        n = s.get('frames')
        require(type(n) is int and n >= 6, f'{sid}: invalid displayed frame count')
        expected = [n-1] if layout == 'last' else [round(i*(n-1)/5) for i in range(6)]
        require(s.get('indices') == expected and all(type(i) is int for i in s['indices']),
                f'{sid}: unexpected frame selection')
        status = a.get('status')
        require(status in (('ABSTAIN', 'ERROR') if pred[sid] == 'UNKNOWN' else ('RATED',)),
                f'{sid}: audit/prediction mismatch')
        if status != 'ERROR' and 'response' in a:
            answer = a['response']
            require(isinstance(answer, dict) and answer.get('success') is True and
                    answer.get('request_id') == a.get('request_id') and isinstance(answer.get('text'), str),
                    f'{sid}: invalid response')
            text = answer['text'].strip()
            require(text == str(pred[sid]) or (status == 'RATED' and re.fullmatch(
                rf'\[\s*{pred[sid]}\s*\]', text)), f'{sid}: changed prediction')
        # Exported runs sometimes only carry manifests. Check media bytes when present.
        files = [('images', root / 'blind' / (s['image_sha256'] + '.jpg'), s['image_sha256'])]
        if 'row' in s:
            require(type(s['row']) is int and s['row'] >= 0, f'{sid}: invalid source row')
            files.append(('videos', root.parent / ('rr%05d.mp4' % s['row']), s['video_sha256']))
        for kind, path, expected_hash in files:
            if path.is_file():
                require(hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash, f'{sid}: changed {kind}')
                verified[kind] += 1
    return SimpleNamespace(source=src, predictions=pred, statuses={k: a['status'] for k, a in audit.items()},
                           run=run, hashes=hashes, verified=verified)


def score(rows, view):
    if not rows:
        return dict(total=0, answered=0, answered_mae='NA', answered_accuracy='NA', overall_accuracy='NA',
                    coverage='NA', correct=0, absolute_error_sum=0, false_fives=0, predicted_fives=0,
                    reference_below_five=0, false_five_rate='NA', model_abstentions=0, runtime_errors=0)
    result = ratings.evaluate((dict(sample_id=r['sample_id'], reward=r['reward']) for r in rows),
                              (dict(sample_id=r['sample_id'], prediction=r[view]) for r in rows))
    result.update(model_abstentions=sum(r[view+'_status'] == 'ABSTAIN' for r in rows),
                  runtime_errors=sum(r[view+'_status'] == 'ERROR' for r in rows),
                  predicted_fives=sum(r[view] == 5 for r in rows),
                  reference_below_five=sum(r['reward'] < 5 for r in rows),
                  false_fives=sum(r[view] == 5 and r['reward'] < 5 for r in rows))
    negatives = result['reference_below_five']
    result['false_five_rate'] = result['false_fives'] / negatives if negatives else 'NA'
    return result


def buckets(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return groups


def equal_group(rows, view):
    scores = [score(group, view) for group in buckets(rows, lambda r: r['group']).values()]
    result = dict(groups=len(scores), answered_groups=sum(s['answered'] > 0 for s in scores),
                  groups_below_five=sum(s['reference_below_five'] > 0 for s in scores))
    for key in ('coverage', 'overall_accuracy', 'answered_accuracy', 'answered_mae', 'false_five_rate'):
        values = [s[key] for s in scores if s[key] != 'NA']
        result[key] = sum(values) / len(values) if values else 'NA'
    return result


def comparison(rows):
    return {**{v: score(rows, v) for v in VIEWS}, 'total': len(rows),
            'groups': len({r['group'] for r in rows}), 'videos': len({r['video_sha256'] for r in rows}),
            'equal_group': {v: equal_group(rows, v) for v in VIEWS}}


def pair_score(pairs, view, common=False):
    good = ties = reversed_count = 0
    groups = set()
    for a, b in pairs:
        if any(r[v] == 'UNKNOWN' for r in (a, b) for v in (VIEWS if common else (view,))):
            continue
        groups.update([a['group'], b['group']])
        direction = (a['reward'] - b['reward']) * (a[view] - b[view])
        good += direction > 0
        ties += direction == 0
        reversed_count += direction < 0
    n = good + ties + reversed_count
    return dict(eligible=len(pairs), answered=n, unanswered=len(pairs)-n, answered_groups=len(groups),
                correct=good, ties=ties, reversed=reversed_count, accuracy=good/n if n else 'NA')


def pair_report(rows, instruction):
    key = (lambda r: r['video_sha256']) if instruction else (lambda r: (r['group'], r['task']))
    field = 'task' if instruction else 'frames'
    pairs = [(a, b) for group in buckets(rows, key).values() for a, b in combinations(group, 2)
             if a['reward'] != b['reward'] and a[field] != b[field]]
    return dict(eligible=len(pairs), groups=len({r['group'] for pair in pairs for r in pair}),
                units=len({key(a) for a, _ in pairs}),
                common={v: pair_score(pairs, v, True) for v in VIEWS},
                **{v: pair_score(pairs, v) for v in VIEWS})


def compare(last, six):
    left, right = load(last, 'last'), load(six, 'six')
    require(left.source.keys() == right.source.keys(), 'layout ID mismatch')
    for key in ('model', 'mode', 'runner_sha256', 'binary_sha256', 'plugin_sha256'):
        require(left.run.get(key) == right.run.get(key), f'layout mismatch: {key}')
    rows = []
    for sid in sorted(left.source):
        a, b = left.source[sid], right.source[sid]
        for key in ('reward', 'group', 'task', 'video_sha256', 'frames', 'row', 'file_name', 'fps', 'declared_frames'):
            require(a.get(key) == b.get(key), f'{sid}: layout mismatch: {key}')
        rows.append(dict(a, last=left.predictions[sid], six=right.predictions[sid],
                         last_status=left.statuses[sid], six_status=right.statuses[sid]))
    shared = [r for r in rows if all(r[v] != 'UNKNOWN' for v in VIEWS)]
    changes = [abs(r['six']-r['reward']) - abs(r['last']-r['reward']) for r in shared]
    common = comparison(shared)
    common.update(six_better=sum(d < 0 for d in changes), tied=changes.count(0),
                  six_worse=sum(d > 0 for d in changes))
    return dict(**comparison(rows), common=common,
                pairs=dict(instruction=pair_report(rows, True), progress=pair_report(rows, False)),
                input_sha256=dict(last=left.hashes, six=right.hashes),
                media_rows_verified=dict(last=left.verified, six=right.verified),
                note='Descriptive only. Derived pairs share trajectories. Ties count in answered pairs. '
                     'Abstained includes model abstentions and runtime errors. False-five rate uses all '
                     'rows with reference below five as denominator. Equal-group answered metrics '
                     'exclude groups without answers. Progress uses displayed frame counts, not declared counts.')


def run(last, six, out):
    report = compare(last, six)
    with out.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(report, allow_nan=False, indent=2) + '\n')
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('last', 'six', 'out'):
        cli.add_argument('--' + k, type=Path, required=True)
    args = cli.parse_args()
    try:
        print(json.dumps(run(args.last, args.six, args.out), allow_nan=False))
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
