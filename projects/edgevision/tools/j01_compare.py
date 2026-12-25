#!/usr/bin/env python3
"""Independent J01 comparison over the frozen package.

--backend NAME=DIR (repeatable; the first is the reference). DIR holds
detections.jsonl and one <id>.f32 raw output per sample. Cross-backend
consistency and accuracy against truth are reported separately.
"""
import argparse
import csv
import json
import pathlib

import numpy as np

from yolo_reference import decode, save, sha_bytes

MATCH_IOU, MATCH_SCORE = .95, .05  # backend consistency (M3 contract)
TRUTH_IOU = .5                     # scoring against human boxes
CUP_BOTTLE = {39: 'bottle', 41: 'cup'}


def iou(a, b):
    l, t, r, d = a
    ll, tt, rr, dd = b
    inter = max(0, min(r, rr) - max(l, ll)) * max(0, min(d, dd) - max(t, tt))
    union = (r - l) * (d - t) + (rr - ll) * (dd - tt) - inter
    return inter / union if union > 0 else 0


def match_consistency(reference, target):
    """Rows are [anchor, class, score, l, t, r, b]; greedy one-to-one, highest reference score first."""
    used, unmatched = set(), []
    for box in sorted(reference, key=lambda b: -b[2]):
        options = [(iou(box[3:], q[3:]), n) for n, q in enumerate(target) if n not in used and q[1] == box[1]]
        overlap, n = max(options, default=(0, -1))
        if n >= 0 and overlap >= MATCH_IOU and abs(box[2] - target[n][2]) <= MATCH_SCORE:
            used.add(n)
        else:
            unmatched.append({'reference': box, 'best_iou': overlap})
    extra = [q for n, q in enumerate(target) if n not in used]
    return len(used), unmatched, extra


def score_truth(predictions, truth_boxes):
    """One-to-one same-class IoU>=0.5; predictions inside crowd regions are ignored, not FP."""
    real = [b for b in truth_boxes if not b['crowd']]
    crowd = [b for b in truth_boxes if b['crowd']]
    used, tp, fp, ignored = set(), 0, 0, 0
    for p in sorted(predictions, key=lambda b: -b[2]):
        options = [(iou(p[3:], g['bbox']), n) for n, g in enumerate(real) if n not in used and g['class_id'] == p[1]]
        overlap, n = max(options, default=(0, -1))
        if n >= 0 and overlap >= TRUTH_IOU:
            used.add(n)
            tp += 1
        elif any(g['class_id'] == p[1] and iou(p[3:], g['bbox']) >= TRUTH_IOU for g in crowd):
            ignored += 1
        else:
            fp += 1
    return {'tp': tp, 'fp': fp, 'fn': len(real) - len(used), 'ignored': ignored}


def read_detections(folder, ids):
    rows = [json.loads(line) for line in (folder / 'detections.jsonl').read_text().splitlines()]
    indexed = {r['image_id']: r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError(f'DUPLICATE_RESULT in {folder}')
    if set(indexed) != ids:
        raise ValueError(f'RESULT_SET_MISMATCH in {folder}: missing={sorted(ids - set(indexed))} '
                         f'unexpected={sorted(set(indexed) - ids)}')
    return indexed


def raw_output(folder, image_id):
    y = np.fromfile(folder / f'{image_id}.f32', np.float32)
    if y.size != 84 * 8400 or not np.isfinite(y).all():
        raise ValueError(f'INVALID_RAW_OUTPUT {folder}/{image_id}')
    return y.reshape(84, 8400)


def raw_errors(a, b):
    result = {}
    for field, sl in (('coord', slice(0, 4)), ('score', slice(4, 84))):
        delta = np.abs(a[sl].astype(np.float64) - b[sl])
        result[f'{field}_max'] = float(delta.max())
        result[f'{field}_p99'] = float(np.quantile(delta, .99))
    return result


def same_parse(a, b):
    return len(a) == len(b) and all(v[:2] == w[:2] and np.allclose(v[2:], w[2:], rtol=0, atol=.001)
                                    for v, w in zip(a, b))


def compare(package, backends, out):
    manifest = json.loads((package / 'input-manifest.json').read_text())['records']
    truth = {int(k): v for k, v in json.loads((package / 'truth.json').read_text()).items()}
    ids = {r['image_id'] for r in manifest}
    if len(ids) != len(manifest) or ids != set(truth):
        raise ValueError('MANIFEST_TRUTH_MISMATCH')
    for r in manifest:
        for suffix, key in (('u8', 'u8_sha256'), ('rgb', 'rgb_sha256')):
            if sha_bytes((package / 'corpus' / f"{r['image_id']}.{suffix}").read_bytes()) != r[key]:
                raise ValueError(f"INPUT_HASH_MISMATCH {r['image_id']}.{suffix}")
    results = {name: read_detections(folder, ids) for name, folder in backends}
    reference_name, reference_dir = backends[0]
    samples, parser_failures = [], []
    for r in manifest:
        iid = r['image_id']
        ref_raw = raw_output(reference_dir, iid)
        t = truth[iid]
        entry = {'image_id': iid, 'scene': t['scene'], 'source': r['source'], 'truth': t['status'], 'backends': {}}
        for name, folder in backends:
            y = ref_raw if name == reference_name else raw_output(folder, iid)
            display = results[name][iid]['display']
            if not same_parse(decode(y, r), display):
                parser_failures.append({'image_id': iid, 'backend': name})
            info = {'detections': len(display),
                    'cup_bottle': {n: sum(b[1] == c for b in display) for c, n in CUP_BOTTLE.items()}}
            if t['boxes'] is not None:
                info['all_classes'] = score_truth(display, t['boxes'])
                info['cup_bottle_score'] = score_truth([b for b in display if b[1] in CUP_BOTTLE],
                                                       [b for b in t['boxes'] if b['class_id'] in CUP_BOTTLE])
            if name != reference_name:
                matched, unmatched, extra = match_consistency(results[reference_name][iid]['display'], display)
                info['vs_reference'] = {'matched': matched, 'unmatched': unmatched, 'extra': extra,
                                        **raw_errors(ref_raw, y)}
            entry['backends'][name] = info
        samples.append(entry)

    totals = {}
    for name, _ in backends:
        total = {'samples': len(samples), 'detections': sum(s['backends'][name]['detections'] for s in samples)}
        for key in ('all_classes', 'cup_bottle_score'):
            scored = [s['backends'][name][key] for s in samples if key in s['backends'][name] and s['truth'] != 'fixture']
            total[key] = {k: sum(x[k] for x in scored) for k in ('tp', 'fp', 'fn', 'ignored')} | {'images': len(scored)}
        empty = [s for s in samples if s['scene'] == 'empty']
        total['empty_table'] = {'images': len(empty),
                                'cup_bottle_false_positives': sum(sum(s['backends'][name]['cup_bottle'].values())
                                                                  for s in empty)}
        if name != reference_name:
            expected = sum(len(results[reference_name][i]['display']) for i in ids)
            actual = sum(len(results[name][i]['display']) for i in ids)
            matched = sum(s['backends'][name]['vs_reference']['matched'] for s in samples)
            fraction = matched / max(expected, actual) if max(expected, actual) else 1.0
            total['vs_reference'] = {'reference': reference_name, 'matched': matched, 'reference_detections': expected,
                                     'target_detections': actual, 'match_fraction': fraction,
                                     'pass': fraction >= .98}
            for key in ('coord_max', 'score_max'):
                total['vs_reference'][key] = max(s['backends'][name]['vs_reference'][key] for s in samples)
        totals[name] = total

    out.mkdir(parents=True, exist_ok=False)
    report = {'reference': reference_name, 'match_iou': MATCH_IOU, 'match_score': MATCH_SCORE,
              'truth_iou': TRUTH_IOU, 'display_confidence': .25, 'parser_failures': parser_failures,
              'totals': totals, 'samples': samples}
    save(out / 'report.json', report)
    with (out / 'per_sample.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['image_id', 'scene', 'source', 'truth', 'backend', 'detections', 'cups', 'bottles',
                         'tp', 'fp', 'fn', 'matched_to_ref', 'unmatched', 'extra', 'coord_max', 'score_max'])
        for s in samples:
            for name, info in s['backends'].items():
                truth_score = info.get('all_classes', {})
                v = info.get('vs_reference')
                writer.writerow([s['image_id'], s['scene'], s['source'], s['truth'], name, info['detections'],
                                 info['cup_bottle']['cup'], info['cup_bottle']['bottle'],
                                 truth_score.get('tp', 'NA'), truth_score.get('fp', 'NA'), truth_score.get('fn', 'NA'),
                                 v['matched'] if v else 'ref', len(v['unmatched']) if v else 'ref',
                                 len(v['extra']) if v else 'ref', f"{v['coord_max']:.4f}" if v else 'ref',
                                 f"{v['score_max']:.5f}" if v else 'ref'])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=pathlib.Path, required=True)
    parser.add_argument('--backend', action='append', required=True, help='NAME=DIR, first is reference')
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    backends = []
    for item in args.backend:
        name, _, folder = item.partition('=')
        if not name or not folder or name in dict(backends):
            raise SystemExit('invalid --backend ' + item)
        backends.append((name, pathlib.Path(folder)))
    report = compare(args.package, backends, args.out)
    print(json.dumps(report['totals'], indent=2))
    failed = bool(report['parser_failures']) or \
        any(not t['vs_reference']['pass'] for t in report['totals'].values() if 'vs_reference' in t)
    print('J01_COMPARE', 'FAIL' if failed else 'PASS')
    raise SystemExit(1 if failed else 0)


if __name__ == '__main__':
    main()
