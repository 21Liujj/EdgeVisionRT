"""Recompute completion errors on the frozen DROID development subset.

No media access, inference, threshold search or modification of reference grades.
Only --source needs the original six-d28/source.jsonl host-side manifest.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import re

from j13_ratings import evaluate, unique_fields

ROOT = Path(__file__).resolve().parents[1]/'evidence'
REPORT = ROOT/'2026-12-30/j11-completion.json'
METHODS = ('constant', 'last', 'six', 'rubric', 'control', 'pruned', 'fused', 'adaptive')
UNKNOWN = 'UNKNOWN'
# Sorted lists of val_row IDs with exactly equal instruction text within one source group.
CLASS_SHA256 = 'dda16c12a22c645f0e3f39ac8bfba2aa337d7fa39313d8c0d1943f4f91107ed0'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def grade(s, truth=False):
    if not truth and s == UNKNOWN:
        return s
    require(s in ('1', '2', '3', '4', '5'), 'invalid grade')
    return int(s)


def load(root):
    digests = {}

    def read(name):
        data = (root/name).read_bytes()
        digests[name] = sha(data)
        return data

    def table(name):
        return csv.DictReader(io.StringIO(read(name).decode('utf-8-sig')))

    rows = {}
    for item in table('ratings.csv'):
        i = int(item['val_row'])
        require(i not in rows and re.fullmatch('[0-9a-f]{16}', item['video_digest16']), 'bad row or video')
        rows[i] = dict(group=item['group'], video=item['video_digest16'], frames=int(item['frames']),
                       reference=grade(item['reference'], True), constant=3,
                       **{k:grade(item[k]) for k in ('last', 'six', 'rubric')})
    require(digests['ratings.csv'] == json.loads(read('measurements.json'))['checksums']['ratings.csv'],
            'ratings digest mismatch')
    require((len(rows), len({r['group'] for r in rows.values()}), len({r['video'] for r in rows.values()}),
             sum(r['reference'] == 5 for r in rows.values())) == (130,28,77,21), 'wrong split')
    control = json.loads(read('flow/score.json'))
    task = json.loads(read('flow/task-score.json'))
    require(control['inputs_sha256'] == task['inputs_sha256'] and
            control['source_sha256'] == task['source_sha256'], 'mismatched runs')
    for item in table('flow/paired.csv'):
        i, k = int(item['val_row']), item['run']
        require(i in rows and k in control['runs'] and k not in rows[i], 'duplicate or unknown run row')
        rows[i][k] = grade(item['prediction'])
    for item in table('flow/tasks.csv'):
        i = int(item['val_row'])
        require(i in rows and 'adaptive' not in rows[i] and rows[i].get('fused') == grade(item['every_frame']),
                'missing, duplicate or misaligned track prediction')
        rows[i]['adaptive'] = grade(item['adaptive'])
    for tag, summary in {**control['runs'], **task['runs']}.items():
        # original is the archived six-panel deployment, every_frame reuses fused.
        k = {'original':'six', 'every_frame':'fused'}.get(tag, tag)
        require(all(k in row for row in rows.values()), 'missing run row')
        stats = evaluate((dict(sample_id=str(i), reward=row['reference']) for i,row in rows.items()),
                         (dict(sample_id=str(i), prediction=row[k]) for i,row in rows.items()))
        require(all(stats[x] == summary[x] for x in ('confusion_matrix', 'abstentions_by_reward', 'total')),
                'archived scores disagree')
    return rows, digests, control['source_sha256']


def derive_classes(rows, source, expected):
    raw = source.read_bytes()
    require(sha(raw) == expected, 'different six-frame source')
    tasks, videos, seen = defaultdict(list), {}, set()
    for line in raw.splitlines():
        record = json.loads(line, object_pairs_hook=unique_fields)
        i, text = record['row'], record['task']
        require(type(i) is int and i in rows and i not in seen and isinstance(text, str) and text.strip(),
                'bad source task')
        seen.add(i)
        r, video = rows[i], record['video_sha256']
        require(re.fullmatch('[0-9a-f]{64}', video) and video[:16] == r['video'] and
                videos.setdefault(video[:16], video) == video and record['group'] == r['group'] and
                record['frames'] == r['frames'] and record['reward'] == r['reference'], 'source mismatch')
        tasks[(record['group'], text)].append(i)
    require(seen == rows.keys(), 'missing source rows')
    return sorted(sorted(v) for v in tasks.values() if len(v) > 1)


def contrasts(rows, classes):
    instruction = {i:i for i in rows}
    assigned = set()
    for group in classes:
        require(len(group) >= 2 and len(set(group)) == len(group) and
                all(i in rows and i not in assigned for i in group) and
                len({rows[i]['group'] for i in group}) == 1, 'invalid instruction class')
        assigned.update(group)
        for i in group:
            instruction[i] = min(group)
    videos = defaultdict(list)
    for i,r in rows.items():
        videos[r['video']].append(i)
    for ids in videos.values():
        require(len({rows[i]['group'] for i in ids}) == 1, 'cross-group video')
        require(len({instruction[i] for i in ids}) == len(ids), 'duplicate video/instruction')
    pos = sorted(i for i,r in rows.items() if r['reference'] == 5)
    neg = sorted(set(rows)-set(pos))
    changed = {i:[j for j in neg if rows[j]['video'] == rows[i]['video']] for i in pos}
    shorter = {i:[j for j in neg if instruction[i] == instruction[j] and rows[j]['frames'] < rows[i]['frames']]
               for i in pos}
    return pos, neg, changed, shorter


def bounds(rows, pos, neg, key):
    """A deterministic decision cannot separate identical inputs within its own bucket."""
    p, n = Counter(key(rows[i]) for i in pos), Counter(key(rows[i]) for i in neg)
    return dict(max_tp_if_zero_fp=sum(count for token,count in p.items() if not n[token]),
                min_fp_if_all_tp=sum(n[token] for token in p))


def rank(a, b):
    if UNKNOWN in (a,b):
        return 'unanswered'
    return 'higher' if a > b else 'tie' if a == b else 'lower'


def ordering(rows, links, method):
    counts = Counter()
    eligible, complete, strict = [], [], []
    for i, others in links.items():
        if not others:
            continue
        eligible.append(i)
        verdicts = [rank(rows[i][method], rows[j][method]) for j in others]
        counts.update(verdicts)
        if 'unanswered' not in verdicts:
            complete.append(i)
        if all(v == 'higher' for v in verdicts):
            strict.append(i)
    return dict(pairs=sum(counts.values()), eligible_positives=len(eligible),
                all_answered_positives=len(complete), strictly_higher_rows=strict,
                **{k:counts[k] for k in ('higher','tie','lower','unanswered')})


def paired(rows, links, a, b):
    changes = Counter()
    for i, others in links.items():
        for j in others:
            before, after = [rank(rows[i][k], rows[j][k]) for k in (a,b)]
            changes[before+'_to_'+after] += 1
    common = {k:v for k,v in changes.items() if 'unanswered' not in k}
    return dict(common_answered=sum(common.values()),
                higher_before=sum(v for k,v in common.items() if k.startswith('higher_')),
                higher_after=sum(v for k,v in common.items() if k.endswith('_higher')),
                transitions=dict(sorted(changes.items())))


def summarize(rows, classes, methods=METHODS):
    pos, neg, changed, shorter = contrasts(rows, classes)
    result = dict(tasks=len(rows), groups=len({r['group'] for r in rows.values()}),
                  videos=len({r['video'] for r in rows.values()}), positives=len(pos), negatives=len(neg),
                  positive_groups=len({rows[i]['group'] for i in pos}),
                  positives_with_both=[i for i in pos if changed[i] and shorter[i]],
                  video_only=bounds(rows, pos, neg, lambda r:r['video']), methods={}, positive_rows=[])
    for i in pos:
        result['positive_rows'].append(dict(val_row=i, group=rows[i]['group'],
            predictions={k:rows[i][k] for k in methods}, same_video_negative_rows=changed[i],
            same_instruction_shorter_negative_rows=shorter[i]))
    for k in methods:
        a, b = ordering(rows, changed, k), ordering(rows, shorter, k)
        result['methods'][k] = dict(
            correct=sum(r[k] == r['reference'] for r in rows.values()),
            answered=sum(r[k] != UNKNOWN for r in rows.values()),
            tp_rows=[i for i in pos if rows[i][k] == 5], fp_rows=[j for j in neg if rows[j][k] == 5],
            positive_outputs=dict(Counter(str(rows[i][k]) for i in pos)),
            negative_outputs=dict(Counter(str(rows[i][k]) for i in neg)),
            grade_only=bounds(rows, pos, neg, lambda r:r[k]),
            same_video=a, same_instruction_shorter=b,
            strictly_higher_in_both=sorted(set(a['strictly_higher_rows']) & set(b['strictly_higher_rows'])))
    result['paired_ordering'] = {
        a+'_to_'+b:dict(same_video=paired(rows, changed, a, b),
                         same_instruction_shorter=paired(rows, shorter, a, b))
        for a,b in [('last','six'), ('control','fused'), ('fused','adaptive')] if a in methods and b in methods}
    return result


def audit(source=None, saved=None):
    rows, inputs, expected = load(ROOT/'2026-12-27')
    classes = derive_classes(rows, source, expected) if source else saved['repeated_instruction_rows']
    require(sha(json.dumps(classes, separators=(',',':')).encode()) == CLASS_SHA256, 'instruction classes changed')
    return dict(scope='DROID development set. Descriptive paired counts only. Completion is exactly grade 5.',
                input_sha256=inputs, source_sha256=expected, repeated_instruction_rows=classes,
                **summarize(rows, classes))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source', type=Path, help='reconstruct instruction classes from six-d28/source.jsonl')
    cli.add_argument('--out', type=Path, help='create a new report instead of verifying the published JSON')
    args = cli.parse_args()
    saved = None if args.out and args.source else json.loads(REPORT.read_bytes(), object_pairs_hook=unique_fields)
    result = audit(args.source, saved)
    if args.out:
        with args.out.open('x', encoding='utf8', newline='\n') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write('\n')
    else:
        require(result == saved, 'published audit differs')
    print(json.dumps({k:result[k] for k in ('tasks','groups','videos','positives','negatives','video_only')}))
