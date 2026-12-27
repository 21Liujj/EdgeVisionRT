"""Recompute J09 agreement from anonymous clip counts. No tracks or engine required."""
import argparse
import csv
import json
from pathlib import Path
import re


SCOPES = ('all', 'cup_bottle', 'skipped_cup_bottle', 'onset_cup_bottle', 'skipped_onset_cup_bottle')
COUNTS = ('frames', 'reference_boxes', 'predicted_boxes', 'matched')
RATIOS = ('matched_over_reference', 'matched_over_predicted')


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def unique(items):
    obj = dict(items)
    check(len(obj) == len(items), 'duplicate JSON key')
    return obj


def integer(text, where):
    check(re.fullmatch(r'0|[1-9][0-9]*', text), where + ' invalid count or clip ID')
    return int(text)


def metrics(counts, where):
    frames, ref, pred, matched = counts
    check(all(type(n) is int and n >= 0 for n in counts), where + ' invalid counts')
    check(matched <= min(ref, pred) and (frames or not (ref or pred)), where + ' impossible counts')
    return dict(zip(COUNTS + RATIOS, (*counts, matched/ref if ref else None,
                                     matched/pred if pred else None)))


def check_ratios(values, computed, where):
    for field, value in zip(RATIOS, values):
        expected = computed[field]
        if expected is None:
            check(value is None, where + ' undefined ' + field)
        else:
            check(type(value) in (int, float) and value == expected, where + ' incorrect ' + field)


def check_scopes(rows, where):
    full, cups, skipped, onset, both = (rows[s] for s in SCOPES)
    check(full[0] == cups[0] > onset[0], where + ' invalid frame coverage')
    check(both[0] <= min(skipped[0], onset[0]) and skipped[0]+onset[0]-both[0] <= full[0],
          where + ' invalid skipped/onset intersection')
    check(both[1] >= both[0] and onset[1]-both[1] >= onset[0]-both[0], where + ' empty onset')
    # Each subset retains whole classes per frame, hence matches and both unmatched
    # populations partition additively even when several classes share one frame.
    def populations(counts):
        _, ref, pred, matched = counts
        return matched, ref-matched, pred-matched
    for a, c, s, o, b in zip(*(populations(r) for r in (full, cups, skipped, onset, both))):
        check(b <= min(s, o) and s+o-b <= c <= a, where + ' inconsistent box subsets')


def verify(folder):
    folder = Path(folder)
    summary = json.loads((folder/'summary.json').read_bytes(), object_pairs_hook=unique)
    runs, videos = summary['runs'], summary['videos']
    check(type(videos) is int and videos > 0 and isinstance(runs, dict) and runs, 'invalid coverage')
    check(all(re.fullmatch('[A-Za-z][A-Za-z0-9_-]{0,39}', n) and n != 'reference' for n in runs),
          'invalid run')
    hashes = summary['tracks_sha256']
    check(isinstance(hashes, dict) and set(hashes) == set(runs) | {'reference'}, 'track digest coverage')
    for value in (summary['mapping_sha256'], summary['engine_sha256'], *hashes.values()):
        check(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value), 'invalid digest')

    clips = {}
    with (folder/'clips.csv').open(encoding='utf8', newline='') as f:
        rows = csv.reader(f, strict=True)
        header = ('run', 'clip', 'scope') + COUNTS + RATIOS
        check(tuple(next(rows, ())) == header, 'invalid CSV header')
        for line, row in enumerate(rows, 2):
            where = f'clips.csv line {line}'
            check(len(row) == len(header), where + ' invalid column count')
            name, clip, scope = row[:3]
            i = integer(clip, where)
            check(name in runs and i < videos and scope in SCOPES, where + ' unknown key')
            group = clips.setdefault((name, i), {})
            check(scope not in group, where + ' duplicate scope')
            counts = tuple(integer(value, where) for value in row[3:7])
            check_ratios([float(s) if s else None for s in row[7:]], metrics(counts, where), where)
            group[scope] = counts
    check(len(clips) == len(runs)*videos, 'missing run or clip')
    reference, result = {}, {}
    for name, reported in runs.items():
        check(set(reported) == set(SCOPES), name + ' missing or extra summary scope')
        result[name] = {}
        for i in range(videos):
            group = clips[name, i]
            where = f'{name} clip {i}'
            check(set(group) == set(SCOPES), where + ' incomplete scope coverage')
            check_scopes(group, where)
            fixed = tuple(group[s][:2] for s in ('all', 'cup_bottle', 'onset_cup_bottle'))
            check(reference.setdefault(i, fixed) == fixed, where + ' reference drift')
        for scope in SCOPES:
            where = f'{name} {scope}'
            totals = tuple(map(sum, zip(*(clips[name, i][scope] for i in range(videos)))))
            computed = metrics(totals, where)
            item = reported[scope]
            check(set(item) == set(computed) and all(type(item[k]) is int and item[k] == computed[k]
                                                     for k in COUNTS), where + ' totals mismatch')
            check_ratios([item[k] for k in RATIOS], computed, where)
            result[name][scope] = computed
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    try:
        result = verify(args.folder)
    except (ValueError, TypeError, KeyError, OSError, OverflowError, csv.Error) as exc:
        parser.error(str(exc))
    print('Verified clip counts against summary. Reference is every-frame YOLO, not ground truth.')
    print('Run   Scope                     Frames     Ref    Pred   Match   M/Ref  M/Pred')
    for name, scopes in result.items():
        for scope, values in scopes.items():
            numbers = ' '.join(f'{values[k]:7d}' for k in COUNTS)
            rates = ' '.join(f'{values[k]:7.2%}' if values[k] is not None else '     NA' for k in RATIOS)
            print(f'{name:<5} {scope:<24} {numbers} {rates}')


if __name__ == '__main__':
    main()
