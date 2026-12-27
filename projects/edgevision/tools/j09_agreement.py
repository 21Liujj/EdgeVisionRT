"""Compare J09 replay boxes to every-frame YOLO detections, not ground truth."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import hashlib
import json
from pathlib import Path
import re

from j09_adaptive import CUP_BOTTLE, match
from j13_flow import check, index, stamp


SCOPES = ('all', 'cup_bottle', 'skipped_cup_bottle', 'onset_cup_bottle', 'skipped_onset_cup_bottle')
FIELDS = ('frames', 'reference_boxes', 'predicted_boxes', 'matched')


def unique(pairs):
    obj = dict(pairs)
    check(len(pairs) == len(obj), 'duplicate JSON field')
    return obj


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique)


def inputs(folder):
    info = decode((folder/'summary.json').read_bytes())
    for field in ('tracks_sha256', 'mapping_sha256', 'engine_sha256'):
        check(isinstance(info.get(field), str) and re.fullmatch('[0-9a-f]{64}', info[field]), field)
    mapping = (folder/'mapping.json').read_bytes()
    check(hashlib.sha256(mapping).hexdigest() == info['mapping_sha256'], 'mapping hash')
    videos, samples = index(decode(mapping))
    for key, value in [('videos', len(videos)), ('tasks', len(samples)),
                       ('frames', sum(m['frames'] for m in videos.values()))]:
        check(info.get(key, value) == value, 'summary '+key)
    return info, videos


def frame(raw, key, i, ns):
    check(raw, 'missing frame')
    row = decode(raw)
    check(isinstance(row, dict) and row.get('session') == key and row.get('size') == [320, 192]
          and all(type(row.get(k)) is int and row[k] == v for k, v in
                  [('generation', 1), ('frame_id', i), ('t_ns', ns)]), 'frame timeline mismatch')
    check(row.get('source') in ('yolo', 'lk', 'template') and isinstance(row.get('tracks'), list), 'frame source')
    ids, boxes = set(), []
    for t in row['tracks']:
        check(isinstance(t, dict), 'invalid track')
        tid, cls, box = t.get('track_id'), t.get('class_id'), t.get('box')
        check(type(tid) is int and tid > 0 and tid not in ids, 'duplicate or invalid track ID')
        check(type(cls) is int and 0 <= cls < 80 and isinstance(box, list) and len(box) == 4
              and all(type(v) in (int, float) for v in box)
              and 0 <= box[0] < box[2] <= 320 and 0 <= box[1] < box[3] <= 192, 'invalid box')
        ids.add(tid)
        boxes.append((cls, box))
    return row['source'], boxes


def measure(ref, pred):
    return Counter(frames=1, reference_boxes=len(ref), predicted_boxes=len(pred), matched=match(ref, pred))


def rates(counts):
    result = {key: counts[key] for key in FIELDS}
    for side in ('reference', 'predicted'):
        n = counts[side+'_boxes']
        result['matched_over_'+side] = counts['matched']/n if n else None
    return result


def update(stats, ref, pred, skipped, onset):
    stats['all'].update(measure(ref, pred))
    for label, classes in [('cup_bottle', CUP_BOTTLE), ('onset_cup_bottle', onset)]:
        if classes:
            counts = measure(*([x for x in boxes if x[0] in classes] for boxes in (ref, pred)))
            stats[label].update(counts)
            if skipped:
                stats['skipped_'+label].update(counts)


def run(ref, runs, out):
    folders = {'reference': ref}
    for spec in runs:
        name, _, path = spec.partition('=')
        check(re.fullmatch('[A-Za-z][A-Za-z0-9_-]{0,39}', name) and path.strip()
              and name not in folders, 'expected unique NAME=DIR')
        folders[name] = Path(path)
    names = list(folders)[1:]
    check(names, 'no candidate')
    base, videos = inputs(ref)
    info = {'reference': base}
    for name in names:
        info[name], _ = inputs(folders[name])
        check(all(base[k] == info[name][k] for k in ('mapping_sha256', 'engine_sha256')),
              'mapping or engine mismatch')

    def blank():
        return {name: {label: Counter() for label in SCOPES} for name in names}

    totals, rows = blank(), []
    hashes = {name: hashlib.sha256() for name in folders}
    counts = {name: Counter() for name in folders}
    with ExitStack() as stack:
        files = {name: stack.enter_context((p/'tracks.jsonl').open('rb')) for name, p in folders.items()}
        for clip, (key, meta) in enumerate(sorted(videos.items())):
            stats, previous = blank(), None
            for i in range(meta['frames']):
                ns = stamp(meta, i)
                for name, stream in files.items():
                    raw = stream.readline()
                    hashes[name].update(raw)
                    source, boxes = frame(raw, key, i, ns)
                    counts[name].update(boxes=len(boxes), empty_frames=int(not boxes))
                    if name == 'reference':
                        check(source == 'yolo', 'reference must detect every frame')
                        reference = boxes
                        current = {c for c, _ in boxes} & CUP_BOTTLE
                        onset = current - previous if previous is not None else set()
                        previous = current
                    else:
                        update(stats[name], reference, boxes, source != 'yolo', onset)
            for name in names:
                for scope, counter in stats[name].items():
                    totals[name][scope].update(counter)
                    rows.append(dict(run=name, clip=clip, scope=scope, **rates(counter)))
        for name, stream in files.items():
            check(not stream.read(1), 'extra frame')
            check(hashes[name].hexdigest() == info[name]['tracks_sha256'], 'tracks hash')
            for k, v in counts[name].items():
                check(info[name].get(k, v) == v, 'summary '+k)
    summary = dict(mapping_sha256=base['mapping_sha256'], engine_sha256=base['engine_sha256'],
                   tracks_sha256={n: h.hexdigest() for n, h in hashes.items()}, videos=len(videos),
                   runs={n: {k: rates(v) for k, v in scopes.items()} for n, scopes in totals.items()},
                   note='Agreement with every-frame YOLO, not ground truth. Greedy same-class IoU >= 0.5. '
                        'Skipped means propagation. Onset selects every box of a newly present reference class '
                        '(39 or 41) absent in the preceding reference frame of this clip. Frame 0 excluded. '
                        'Undefined ratios are null in JSON and blank in CSV. Clip IDs are zero-based ordinals.')
    out.mkdir(parents=True, exist_ok=False)
    with (out/'clips.csv').open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    with (out/'summary.json').open('x', encoding='utf8', newline='\n') as f:
        print(json.dumps(summary, indent=2, allow_nan=False), file=f)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ref', type=Path, required=True)
    parser.add_argument('--run', action='append', required=True, metavar='NAME=DIR')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.ref, args.run, args.out)['runs']))
