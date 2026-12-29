"""Causal J04 bottle proposal ablation. Extra boxes are suggestions, never confirmed tracks."""
import argparse
from collections import Counter
from pathlib import Path
import json

from j09_object_score import check, decode, iou, load_source, sha
from j04_robot_score import read

VARIANTS = ('base', 'weak20', 'weak10', 'repeat10', 'center10', 'union10')


def small(b):
    c, s, x, y, u, v = b
    return c == 39 and s >= .10 and 0 < min(u-x, v-y) < 16


def propose(boxes, previous, center):
    """All variants retain the same strong boxes. Max one new candidate per frame."""
    strong = [b for b in boxes if b[1] >= .30]
    variants = dict.fromkeys(VARIANTS)
    pool = [b for b in boxes if small(b)]
    if not any(b[0] == 39 for b in strong):
        weak = max(pool, key=lambda b: b[1], default=None)
        crop = next((b for b in center if small(b)), None)
        if weak:
            variants['weak10'] = weak
            if weak[1] >= .20:
                variants['weak20'] = weak
            if any(iou(weak[2:], b[2:]) >= .30 for b in previous):
                variants['repeat10'] = weak
        variants['center10'] = crop
        variants['union10'] = weak or crop
    return strong, variants, pool


def manifest(folder):
    meta = decode((folder/'run.json').read_bytes())
    return {v: i for i, v in enumerate(sorted(meta['videos']))}


def replay(full, center, lookup):
    videos = decode((full/'run.json').read_bytes())['videos']
    episodes = {lookup[v]: dict(width=320, height=180, frames=n) for v, n in videos.items()}
    a, original = read(full, 'rtm', lookup, episodes)
    b, crops = read(center, 'center', lookup, episodes)
    check(a['model'] == b['model'] and a['backend'] == b['backend'], 'model or backend changed')
    check(b['roi'] == [70, 0, 250, 180], 'crop changed')
    previous, results = [], {}
    for key in sorted(original):
        row, crop = original[key], crops[key]
        check(row['bgr'] == crop['bgr'] and len(crop['boxes']) <= 1, 'wrong source or proposal count')
        if key[1] == 0:
            previous = []
        strong, extra, previous = propose(row['boxes'], previous, crop['boxes'])
        results[key] = dict(strong=strong, extra=extra, tensor=crop['tensor'], bgr=row['bgr'])
    return results, a, b


def fingerprint(rows, lookup):
    names = {i: v for v, i in lookup.items()}
    digest = []
    counts = Counter()
    for (i, f), row in rows.items():
        digest.append(json.dumps([names[i], f, row['extra']], sort_keys=True, allow_nan=False))
        counts.update(k for k, v in row['extra'].items() if v)
    return dict(frames=len(rows), proposals=dict(counts), digest=sha('\n'.join(sorted(digest)).encode()))


def stats(keys, rows, episodes, truth, mode):
    counts = Counter(dict(frames=0, hits=0, added=0, off_target_class=0, bottle_boxes=0))
    for k in keys:
        r = rows[k]
        cls = episodes[k[0]]['class_id']
        candidate = r['extra'][mode]
        boxes = r['strong'] + ([candidate] if candidate else [])
        counts['frames'] += 1
        counts['added'] += int(candidate is not None)
        counts['off_target_class'] += int(candidate is not None and cls != 39)
        counts['bottle_boxes'] += sum(b[0] == 39 for b in boxes)
        counts['hits'] += int(any(b[0] == cls and iou(b[2:], truth[k]) >= .5 for b in boxes))
    return dict(counts)


def score(root, frozen):
    episodes, videos, labels, groups = {}, {}, {}, {}
    for name in ['pilot', 'confirm']:
        e, v, t, src = load_source(root/name)
        check(all(src[k] == frozen['sources'][name][k] for k in src), 'changed source')
        check(not (set(e) & set(episodes) or set(v) & set(videos)), 'overlap')
        groups[name] = list(t)
        episodes.update(e)
        videos.update(v)
        labels.update(t)
    report, tensors = {}, {}
    for side, folder in [('host', 'host_scalar'), ('jetson', 'jetson')]:
        rows, a, b = replay(root/folder/'rtm', root/folder/'center', videos)
        expected = frozen['runs'][side]['rtm']
        check(a['sha256'] == expected['sha256'] and a['model'] == expected['model']
              and a['backend'] == expected['backend'], 'wrong base')
        if side == 'host':
            check(b['first_frame_kernels'].get('CUDAExecutionProvider', 0) > 0, 'no CUDA')
        for key, row in rows.items():
            sig = row['bgr'], row['tensor']
            check(tensors.setdefault(key, sig) == sig, 'unpaired center inputs')
        detail = report[side] = dict(replay=fingerprint(rows, videos),
                                     center={k: v for k, v in b.items() if k != 'videos'})
        for group, keys in groups.items():
            agg = {mode: stats(keys, rows, episodes, labels, mode) for mode in VARIANTS}
            check(agg['base']['hits'] == frozen['groups'][group][side]['rtm']['hit'], 'baseline changed')
            bottles = {eid: [k for k in keys if k[0] == eid] for eid in sorted({k[0] for k in keys})
                       if episodes[eid]['class_id'] == 39}
            for values in bottles.values():
                for mode, summary in agg.items():
                    summary.setdefault('bottles', {})[values[0][0]] = stats(values, rows, episodes, labels, mode)['hits']
            detail[group] = agg
    report['paired_frames'] = len(tensors)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--blind', action='store_true', help='Only summarize anonymous rtm and center proposals')
    p.add_argument('--frozen', type=Path, default=Path('evidence/2026-12-29/j04.json'))
    args = p.parse_args()
    if args.blind:
        lookup = manifest(args.root/'rtm')
        records, _, _ = replay(args.root/'rtm', args.root/'center', lookup)
        result = fingerprint(records, lookup)
    else:
        result = score(args.root, decode(args.frozen.read_bytes()))
    with args.out.open('x') as f:
        json.dump(result, f, allow_nan=False, indent=2, sort_keys=True)
        f.write('\n')
