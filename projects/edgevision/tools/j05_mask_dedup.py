"""Audit cached J05 bottle/cup masks before tracking. No inference or hand edits.

python3 -B tools/j05_mask_dedup.py --cache RUN/frames.jsonl --out NEW [--apply]
python3 -B tools/j05_pipeline.py replay --cache NEW/frames.jsonl --out REPLAY

Default is a byte-preserving control. --apply is an experimental single-frame
ablation. Inspect audit.jsonl and compare on independent clips before adoption.
"""
import argparse
import hashlib
import itertools
import json
import math
import pathlib
from collections import Counter

import numpy as np


GATES = {'box_inter_min': 0.95, 'mask_inter_min': 0.95, 'mask_iou': 0.70}


def decode(mask):
    from pycocotools import mask as coco
    return coco.decode(mask).astype(bool)


def box_inter_min(a, b):
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((p[2] - p[0]) * (p[3] - p[1]) for p in (a, b))
    return x * y / smaller


def inspect_frame(record):
    """Return original indices. Never merge a chain of competing proposals."""
    width, height = record['size']
    dets = record['detections']
    originals, masks, pairs = [], [], []
    for i, d in enumerate(dets):
        box = d['box']
        if (not all(math.isfinite(x) for x in box) or box[0] >= box[2] or box[1] >= box[3]
                or not 0 <= d['score'] <= 1):
            raise ValueError(f'Invalid detection {i} in frame {record["frame_id"]}')
        if d['mask']['size'] != [height, width]:
            raise ValueError(f'Mask size mismatch {i} in frame {record["frame_id"]}')
        mask = decode(d['mask'])
        if mask.shape != (height, width):
            raise ValueError('Decoded mask shape mismatch')
        masks.append(mask)
        originals.append({'index': i, 'class_id': d['class_id'], 'box': box,
                          'score': d['score'], 'mask_area_px': int(np.count_nonzero(mask))})

    degree = Counter()
    for i, j in itertools.combinations(range(len(dets)), 2):
        a, b = originals[i], originals[j]
        box_overlap = box_inter_min(a['box'], b['box'])
        if not box_overlap:
            continue
        inter = int(np.count_nonzero(masks[i] & masks[j]))
        small = min(a['mask_area_px'], b['mask_area_px'])
        union = a['mask_area_px'] + b['mask_area_px'] - inter
        pair = {'indices': [i, j], 'box_inter_min': box_overlap,
                'mask_inter_min': inter / small if small else 0.0,
                'mask_iou': inter / union if union else 0.0}
        if a['class_id'] != b['class_id']:
            pair['reason'] = 'cross_class_keep'
        elif a['class_id'] not in (39, 41):
            pair['reason'] = 'other_class_keep'
        elif not all(pair[k] >= threshold for k, threshold in GATES.items()):
            pair['reason'] = 'insufficient_overlap_keep'
        else:
            degree.update([i, j])
            pair['reason'] = 'candidate'
        pairs.append(pair)

    drop = []
    for pair in pairs:
        if pair['reason'] != 'candidate':
            continue
        i, j = pair['indices']
        if degree[i] != 1 or degree[j] != 1:
            pair['reason'] = 'ambiguous_group_keep'
        elif dets[i]['score'] == dets[j]['score']:
            pair['reason'] = 'tied_score_keep'
        else:
            pair['lower_score_index'] = i if dets[i]['score'] < dets[j]['score'] else j
            drop.append(pair['lower_score_index'])
    return {'original': originals, 'overlapping_pairs': pairs, 'proposed_drop': sorted(drop)}


def process(cache, out, apply=False):
    out.mkdir(parents=True, exist_ok=False)
    before, after, reasons = Counter(), Counter(), Counter()
    source, result = hashlib.sha256(), hashlib.sha256()
    frames = changed = proposed = 0
    pending = out / 'frames.jsonl.partial'
    with cache.open('rb') as src, pending.open('xb') as dst, (out / 'audit.jsonl').open('x') as audit:
        for raw in src:
            record = json.loads(raw)
            row = inspect_frame(record)
            row.update({k: record[k] for k in ('session', 'generation', 'frame_id', 't_s')})
            row['dropped'] = row['proposed_drop'] if apply else []
            reasons.update(p['reason'] for p in row['overlapping_pairs'])
            frames += 1
            proposed += len(row['proposed_drop'])
            before.update(d['class_id'] for d in record['detections'])
            output = raw
            if row['dropped']:
                changed += 1
                record['detections'] = [d for i, d in enumerate(record['detections']) if i not in row['dropped']]
                output = (json.dumps(record, allow_nan=False) + '\n').encode()
            after.update(d['class_id'] for d in record['detections'])
            source.update(raw)
            result.update(output)
            dst.write(output)
            audit.write(json.dumps(row, allow_nan=False) + '\n')
    if not frames:
        raise ValueError('No cached frames')
    summary = {'experiment': 'same-class nested masks before J05 replay', 'apply': apply, 'gates': GATES,
               'cache': str(cache), 'source_sha256': source.hexdigest(), 'output_sha256': result.hexdigest(),
               'frames': frames, 'changed_frames': changed, 'proposed_drops': proposed,
               'class_counts_before': dict(before), 'class_counts_after': dict(after),
               'overlapping_pairs_by_reason': dict(reasons)}
    pending.rename(out / 'frames.jsonl')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True, help='new directory')
    parser.add_argument('--apply', action='store_true', help='remove only proposed duplicates in the new copy')
    args = parser.parse_args()
    print(json.dumps(process(args.cache, args.out, args.apply), indent=2))
