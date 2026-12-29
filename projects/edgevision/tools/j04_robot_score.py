"""Join anonymous J04 predictions to pinned Primary boxes on the scoring host only."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import median

import j09_object_score as ref

KINDS = ('yolo', 'rtm', 'tiles')
WATCH = [39, 41, 45]
SIDES = ('host', 'jetson')


def describe(r, truth, cls, kind):
    """Best per-frame box hit, no assignment, ID or false-positive inference."""
    overlaps = [(i, s, ref.iou(b, truth)) for i, s, *b in r['boxes']]
    main = [(i, v) for i, s, v in overlaps if (s >= .30 if kind == 'rtm' else s > .25)]
    best = max((v for i, v in main if i == cls), default=0.)
    any_iou = max((v for i, v in main), default=0.)
    aligned = [(i, s) for i, s, v in overlaps if v >= .5]
    peak = max((s for i, s in aligned if i == cls), default=0.)
    data = dict(hit=best >= .5, agnostic=any_iou >= .5, low=peak > .05,
                n=len(main), nlow=len(overlaps), near=.3 <= best < .5,
                at25=peak > .25, n25=sum(s > .25 for _, s, _ in overlaps))
    if kind == 'yolo':
        idx = WATCH.index(cls)+1
        raw = [p for p in r['pre'] if p[idx] > .05 and ref.iou(p[4:], truth) >= .5]
        data['raw_low'] = bool(raw)
        eligible = [p for p in raw if p[idx] > .25]
        if data['hit']:
            reason = 'hit'
        elif any(p[0] == cls for p in eligible):
            reason = 'suppressed'
        elif eligible:
            reason = 'not_top1'
        elif data['low']:
            reason = 'below_threshold'
        elif data['agnostic']:
            reason = 'other_class'
        elif data['near']:
            reason = 'near_box'
        else:
            reason = 'remaining'
        data['reason'] = reason
    return data


def read(folder, kind, lookup, episodes):
    meta = ref.decode((folder/'run.json').read_bytes())
    data = folder/'boxes.jsonl.gz'
    ref.check(meta['detector'] == kind and meta['floor'] == .05 and meta['watch'] == WATCH
              and ref.sha(data.read_bytes()) == meta['sha256'], 'probe identity or digest')
    ref.check(meta['videos'] == {v: episodes[i]['frames'] for v, i in lookup.items()}, 'clip manifest')
    seen = {}
    with gzip.open(data, 'rt') as stream:
        for line in stream:
            r = ref.decode(line)
            eid, f = lookup[r['video']], ref.integer(r['frame'])
            e = episodes[eid]
            ref.check(f < e['frames'] and (eid, f) not in seen, 'frame index or duplicate')
            ref.digest(r['tensor'])
            ref.digest(r['bgr'])
            for cls, score, *b in r['boxes']:
                ref.check(ref.integer(cls) < 80 and .05 < score <= 1, 'bad class/score')
                ref.box(b, e)
            for cls, a, b, c, *coords in r['pre']:
                ref.check(kind == 'yolo' and ref.integer(cls) < 80
                          and all(0 <= s <= 1 for s in (a, b, c)), 'bad raw candidate')
                ref.box(coords, e)
            seen[eid, f] = r
    ref.check(len(seen) == sum(meta['videos'].values()), 'missing inference frames')
    return meta, seen


def compare(a, b):
    return dict(both=sum(x and y for x, y in zip(a, b)),
                first_only=sum(x and not y for x, y in zip(a, b)),
                second_only=sum(y and not x for x, y in zip(a, b)),
                neither=sum(not x and not y for x, y in zip(a, b)))


def aggregate(keys, results):
    output = {'frames': len(keys)}
    for side in SIDES:
        d = output[side] = {}
        masks = {}
        for kind in KINDS:
            rows = [results[side, kind][key] for key in keys]
            masks[kind] = [r['hit'] for r in rows]
            d[kind] = {k: sum(r[k] for r in rows) for k in ('hit', 'agnostic', 'low', 'n', 'nlow', 'near', 'at25', 'n25')}
            if kind == 'yolo':
                d['yolo']['raw_low'] = sum(r['raw_low'] for r in rows)
                d['reasons'] = dict(Counter(r['reason'] for r in rows))
        for name in ('rtm', 'tiles'):
            d['yolo_vs_'+name] = compare(masks['yolo'], masks[name])
    for kind in KINDS:
        output[kind+'_pair'] = compare(*[[results[side, kind][k]['hit'] for k in keys] for side in SIDES])
    return output


def score(root, historical):
    episodes, lookup, truth, splits, original, phases = {}, {}, {}, {}, {}, {}
    report = dict(runs={}, sources={}, comparison={}, groups={})
    for split, name in [('pilot', 'primary'), ('confirm', 'val9')]:
        e, v, t, info = ref.load_source(root/split)
        ref.check(not (lookup.keys() & v.keys() or episodes.keys() & e.keys()), 'split overlap')
        ledger = ref.decode((historical/name/'summary.json').read_bytes())
        ref.check(info == ledger['source'] and info['frames'] == len(t), 'wrong frozen truth')
        archived = root/'board'/(split+'-B0')
        old, engine, digest = ref.evaluate(archived, e, v, t)
        ref.check(engine == ledger['engine_sha256'] and digest == ledger['predictions_sha256']['B0'],
                  'wrong B0 replay')
        report['sources'][split] = dict(**info, original_b0=digest, engine=engine)
        for line in (root/split/'boxes.jsonl').read_bytes().splitlines():
            r = ref.decode(line)
            phases[r['episode_id'], r['frame_id']] = r['phase']
        splits[split] = list(t)
        original.update(old)
        episodes.update(e)
        lookup.update(v)
        truth.update(t)

    results, image_hashes, tensors = {}, {}, {}
    for side in SIDES:
        runs = report['runs'][side] = {}
        for kind in KINDS:
            folder = root/('host_scalar' if side == 'host' else 'jetson')
            meta, frames = read(folder/kind, kind, lookup, episodes)
            if side == 'host':
                expected = ('7073920079fae86c7a341eedd10be88ede80ec8832501d76b0116faed24b35b0'
                            if kind == 'rtm' else 'e4b6513441dd6ba0976b5ab2b9702811f5a2265342baa0aca0c082cffdea7940')
                ref.check(meta['model'] == expected, 'wrong frozen ONNX')
                ref.check(meta['backend'] == 'ORT CUDA' and
                          meta['first_frame_kernels'].get('CUDAExecutionProvider', 0) > 0, 'host backend')
            else:
                ref.check(meta['backend'] == 'TensorRT', 'board backend')
                if kind == 'rtm':
                    ref.check(meta['model'] == '396512e891fec6b4c750f9566181a4ba3b7d85a8c8bdb8cb991cdc2ca21b6adf',
                              'wrong frozen RTMDet engine')
                if kind == 'yolo':
                    ref.check(all(meta['model'] == r['engine'] for r in report['sources'].values()), 'B0 engine')
            if kind == 'tiles':
                ref.check(meta['model'] == runs['yolo']['model'], 'tiles model mismatch')
            runs[kind] = {k: v for k, v in meta.items() if k != 'videos'}
            rows = results[side, kind] = {}
            for key, r in frames.items():
                ref.check(image_hashes.setdefault(key, r['bgr']) == r['bgr'], 'different BGR frames')
                ref.check(tensors.setdefault((kind, key), r['tensor']) == r['tensor'], 'different input tensors')
                rows[key] = describe(r, truth[key], episodes[key[0]]['class_id'], kind)
            del frames
    report['comparison'] = dict(identical_frames=len(image_hashes), identical_tensor_sets=len(tensors),
                                b0_hit_changes=sum((o[2] >= .5) != results['jetson', 'yolo'][k]['hit']
                                                   for k, o in original.items()),
                                b0_agnostic_changes=sum((o[3] >= .5) != results['jetson', 'yolo'][k]['agnostic']
                                                        for k, o in original.items()))
    ref.check(report['comparison']['b0_hit_changes'] == report['comparison']['b0_agnostic_changes'] == 0,
              'B0 verdicts changed from the frozen replay')
    for split, keys in splits.items():
        g = report['groups'][split] = aggregate(keys, results)
        g['episodes'] = {}
        by_phase, by_class, by_width = defaultdict(list), defaultdict(list), defaultdict(list)
        for k in keys:
            by_phase[phases[k]].append(k)
            by_class[episodes[k[0]]['category']].append(k)
            x, y, u, v = truth[k]
            by_width['short_lt16' if min(u-x, v-y) < 16 else 'short_ge16'].append(k)
        for name, groups in [('phase', by_phase), ('category', by_class), ('size', by_width)]:
            g[name] = {label: compact(items, results) for label, items in groups.items()}
        for eid in sorted({k[0] for k in keys}):
            items = [k for k in keys if k[0] == eid]
            boxes = [truth[k] for k in items]
            summary = compact(items, results)
            summary.update(category=episodes[eid]['category'],
                           median_wh=[median(b[i+2]-b[i] for b in boxes) for i in [0, 1]],
                           edge=sum(x <= 1 or y <= 1 or u >= 319 or v >= 179 for x, y, u, v in boxes))
            g['episodes'][eid] = summary
    return report


def compact(keys, results):
    row = dict(frames=len(keys))
    for side in SIDES:
        row[side] = {kind: sum(results[side, kind][k]['hit'] for k in keys) for kind in KINDS}
    row['yolo_raw_low'] = sum(results['jetson', 'yolo'][k]['raw_low'] for k in keys)
    for kind in KINDS:
        row[kind+'_low'] = sum(results['jetson', kind][k]['low'] for k in keys)
    return row


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--historical', type=Path, default=Path('evidence/2026-12-28/vision'))
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    summary = score(args.root, args.historical)
    with args.out.open('x') as out:
        json.dump(summary, out, indent=2, sort_keys=True, allow_nan=False)
        out.write('\n')
