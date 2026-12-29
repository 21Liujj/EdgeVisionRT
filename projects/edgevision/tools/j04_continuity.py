"""Blind J04 candidate continuity on the frozen 14-clip Jetson replay. No labels or inference."""
import argparse
import json
from itertools import groupby
from pathlib import Path

from j04_bottle import VARIANTS, fingerprint, manifest, replay
from j09_object_score import check, decode, digest, integer, iou

# Anonymous pins from 2026-12-29/j04.json and j04-bottle.json. Never open scoring data.
PIN = dict(engine='396512e891fec6b4c750f9566181a4ba3b7d85a8c8bdb8cb991cdc2ca21b6adf',
           rtm='135ffb9d3bd11577dddc7c2634f10ec36f8ee1e3a581586d1371284ca288c34d',
           proposals='092e4e3c44fc4975e95bd259a69be1b26e61cdc2a29cdf2d7d44ef298742f738')
EXPECTED = dict(base=0, weak20=472, weak10=1360, repeat10=1204, center10=1801, union10=1958)
NOTE = ('Class 39 availability in source frames. Interruption measures absence of any bottle '
        'candidate. No labels, identity, recall, false-positive or task-success inference.')


def runs(mask):
    return [sum(1 for _ in group) for present, group in groupby(mask) if present]


def describe(strong, extras):
    """Measure optional proposals and interruptions of strong + optional separately."""
    check(len(strong) == len(extras) > 0, 'empty or unpaired clip')
    added = [b is not None for b in extras]
    check(not any(s and a for s, a in zip(strong, added)), 'extra masked by strong bottle')
    spans = runs(added)
    present = [bool(s or a) for s, a in zip(strong, added)]
    empty = runs(not p for p in present)
    occupied = [i for i, p in enumerate(present) if p]
    inner = [j-i-1 for i, j in zip(occupied, occupied[1:]) if j-i > 1]
    jumps = sum(iou(a[2:], b[2:]) < .30 for a, b in zip(extras, extras[1:])
                if a is not None and b is not None)
    return dict(added=sum(added), runs=len(spans), longest_run=max(spans, default=0),
                singletons=spans.count(1), adjacent_jumps=jumps,
                to_strong=sum(a and bool(s) for a, s in zip(added, strong[1:])),
                to_empty=sum(a and not p for a, p in zip(added, present[1:])),
                ends_added=int(added[-1]), available=len(occupied),
                longest_empty=max(empty, default=0), inner_breaks=len(inner),
                longest_inner=max(inner, default=0))


def per_clip(rows):
    strong = [sum(b[0] == 39 for b in r['strong']) for r in rows]
    variants = {v: describe(strong, [r['extra'][v] for r in rows]) for v in VARIANTS}
    return dict(frames=len(rows), strong_frames=sum(map(bool, strong)),
                strong_boxes=sum(strong), variants=variants)


def check_spans(m, n, strong):
    """Reject impossible clip statistics even when a summary was recomputed."""
    a, k, one = m['added'], m['runs'], m['singletons']
    available, empty = a+strong, n-a-strong
    check(available == m['available'] <= n and one <= k <= a, 'availability')
    check(m['ends_added'] <= 1 and m['to_strong'] <= strong and m['to_empty'] <= empty
          and m['to_strong']+m['to_empty']+m['ends_added'] == k, 'unaccounted end')
    check(m['adjacent_jumps'] <= a-k, 'adjacent denominator')
    longest = m['longest_run']
    if k == one:
        check(a == one and longest == int(a > 0), 'invalid singleton runs')
    else:
        # One run reaches the maximum, other non-singleton runs have at least two frames.
        check(longest >= 2 and one+longest+2*(k-one-1) <= a <= one+longest*(k-one),
              'invalid run lengths')
    gaps, inner, overall = m['inner_breaks'], m['longest_inner'], m['longest_empty']
    check(gaps <= max(0, available-1) and bool(gaps) == bool(inner)
          and inner <= overall <= empty, 'invalid gap')
    if not available:
        check(overall == n, 'empty clip must have one full-length gap')
    else:
        # A longer gap outside the interior must be a leading or a trailing gap.
        minimum = gaps + max(0, inner-1) + (overall if overall > inner else 0)
        check(minimum <= empty <= gaps*inner + (2-m['ends_added'])*overall
              and m['to_empty'] <= gaps + 1-m['ends_added'], 'invalid gap lengths')


def aggregate(clips):
    """Never join runs over clip boundaries. Maxima are worst/longest individual spans."""
    check(len(clips) > 0, 'empty replay')
    fields = set(describe([0], [None]))
    for c in clips:
        check(set(c) == {'frames', 'strong_frames', 'strong_boxes', 'variants'}, 'clip fields')
        n, s = integer(c['frames']), integer(c['strong_frames'])
        boxes = integer(c['strong_boxes'])
        check(0 < n and s <= min(n, boxes) and bool(s) == bool(boxes), 'strong denominator')
        modes = c['variants']
        check(set(modes) == set(VARIANTS), 'variants')
        for m in modes.values():
            check(set(m) == fields and all(integer(x) <= n for x in m.values()), 'bad fields')
            check_spans(m, n, s)
        add = {v: modes[v]['added'] for v in VARIANTS}
        check(add['base'] == 0 and max(add['weak20'], add['repeat10']) <= add['weak10']
              and max(add['weak10'], add['center10']) <= add['union10'] <= add['weak10']+add['center10'],
              'variant containment')
    result = {key: sum(c[key] for c in clips) for key in ('frames', 'strong_frames', 'strong_boxes')}
    result['variants'] = {
        v: {key: (max if key.startswith('longest_') else sum)(c['variants'][v][key] for c in clips)
            for key in fields} for v in VARIANTS}
    return result


def verify(report):
    check(set(report) == {'source', 'note', 'clips', 'summary'} and report['note'] == NOTE
          and report['source'] == PIN, 'source metadata')
    clips = report['clips']
    check(len(clips) == 14, 'expected 14 anonymized clips')
    total = aggregate(clips)
    # JSON distinguishes booleans and fractional counts from integer counters.
    check(json.dumps(report['summary'], sort_keys=True) == json.dumps(total, sort_keys=True)
          and total['frames'] == 3069 and total['strong_boxes'] == 575,
          'summary or corpus')
    check({v: item['added'] for v, item in total['variants'].items()} == EXPECTED, 'proposal counts')


def analyze(root):
    lookup = manifest(root/'rtm')
    for name in lookup:
        digest(name)
    rows, a, _ = replay(root/'rtm', root/'center', lookup)
    check(a['backend'] == 'TensorRT' and a['model'] == PIN['engine']
          and a['sha256'] == PIN['rtm'], 'wrong monitor or frozen RTM output')
    check(fingerprint(rows, lookup)['digest'] == PIN['proposals'], 'changed blind candidates')
    clips = []
    for name, i in lookup.items():
        n = integer(a['videos'][name])
        clips.append(per_clip([rows[i, f] for f in range(n)]))
    result = dict(source=PIN, note=NOTE, clips=clips, summary=aggregate(clips))
    verify(result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--root', type=Path)
    action.add_argument('--verify', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.verify and not args.out:
        data = decode(args.verify.read_bytes())
        verify(data)
    elif args.root and args.out:
        data = analyze(args.root)
        with args.out.open('x', encoding='utf8') as f:
            json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
            f.write('\n')
    else:
        parser.error('use --root DIR --out NEW.json or --verify REPORT.json')
    print(json.dumps(data['summary'], sort_keys=True, allow_nan=False))
