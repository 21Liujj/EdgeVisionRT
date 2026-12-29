"""Paired COCO ground-truth transitions in the frozen J01 multi-label PTQ predictions."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import hashlib
import io
import json
import math
from pathlib import Path

from j09_object_score import check, decode, digest, integer, unique


FROZEN = Path(__file__).resolve().parents[1]/'evidence/2026-12-27/ptq/metrics.json'
# SHA-256 of the sorted run.json outputs mapping (168 hashes per archived run).
OUTPUTS = {
    'float12': '9b6bcd83b18473179f0cfb178e69d95f48157f81a1a22ef0c7647ee9257d9944',
    'float13': '9b6bcd83b18473179f0cfb178e69d95f48157f81a1a22ef0c7647ee9257d9944',
    'qdq': '8f51a3bf5f3b783630179ee34971c1b0d6944ae16f0f04c89dc9a6828023dc51',
    'fp16': '94d3ae7da2b6f7942bd2d4fe10f33711643af8d5dfb8010c900d203d903b3c35',
    'mixed': '40b68ce8f83b2f96330233929c5fe8a7f3382920518a4d7834a66f59287395e9',
}
NOTE = ('COCO bbox, same image and category, IoU >= 0.50, all areas, top 100 per category, '
        'ignore crowd. Post-NMS multi-label scores H > .25, N (.20,.25], L (.001,.20], '
        '- unmatched. GT area small < 32^2, medium < 96^2, large otherwise. '
        'One row per nonignored GT. No per-anchor or single-label attribution.')


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def band(score):
    check(type(score) in (int, float) and .001 < score <= 1, 'invalid score')
    return 'H' if score > .25 else 'N' if score > .20 else 'L'


def size(area):
    check(type(area) in (int, float) and math.isfinite(area) and area > 0, 'GT area')
    return 'small' if area < 32**2 else 'medium' if area < 96**2 else 'large'


def matches(entries, all_range):
    """COCOeval assigns in descending score order, so later low scores cannot steal a hit."""
    scores = {}
    counts = dict(above=0, ignored=0, false_positive=0)
    for e in entries:
        if e is None or list(e['aRng']) != list(all_range):
            continue
        check(e['maxDet'] == 100, 'unexpected maxDet')
        ids = {i for i, skip in zip(e['gtIds'], e['gtIgnore']) if not skip}
        check(not ids.intersection(scores), 'duplicate annotation')
        scores.update(dict.fromkeys(ids, '-'))
        for score, matched, ignore in zip(e['dtScores'], e['dtMatches'][0], e['dtIgnore'][0]):
            status = band(score)
            if status == 'H':
                counts['above'] += 1
                counts['ignored'] += int(ignore)
                counts['false_positive'] += int(not ignore and not matched)
            if matched and not ignore:
                key = int(matched)
                check(key in ids and scores[key] == '-', 'duplicate or wrong assignment')
                scores[key] = status
    return scores, counts


def evaluate(folder, name, frozen, labels, ids):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    run = decode((folder/'run.json').read_bytes())
    metrics = decode((folder/'held-metrics.json').read_bytes())
    outputs = run['outputs']
    check(set(outputs) == {str(i) for i in ids}, 'held outputs')
    for value in outputs.values():
        digest(value)
    outputs_sha = sha(json.dumps(outputs, sort_keys=True, separators=(',', ':')).encode())
    check(run['truth'] == frozen['eval']['fp16']['truth'] and run['metrics'] == metrics, 'run metadata')
    if name in OUTPUTS:
        pin = frozen['eval'][name]
        check(all(run[k] == v for k, v in pin.items()) and outputs_sha == OUTPUTS[name], 'changed '+name)
    truth = folder/'instances_subset.json'
    check(truth.read_bytes() == labels, 'subset mismatch')
    raw = (folder/'held-coco-predictions.json').read_bytes()
    predictions = json.loads(raw, object_pairs_hook=unique)
    check(metrics['images'] == len(ids) and metrics['predictions'] == len(predictions), 'denominators')
    with redirect_stdout(io.StringIO()):
        gt = COCO(str(truth))
        check(set(gt.imgs) == ids and len(gt.cats) == 80 and gt.cats[44]['name'] == 'bottle'
              and gt.cats[47]['name'] == 'cup', 'changed labels')
        for d in predictions:
            check(d['image_id'] in ids and d['category_id'] in gt.cats, 'unexpected prediction')
            check(len(d['bbox']) == 4 and all(math.isfinite(x) and x >= 0 for x in d['bbox']), 'bbox')
            band(d['score'])
        ev = COCOeval(gt, gt.loadRes(predictions), 'bbox')
        ev.params.imgIds = sorted(ids)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    check(len(metrics['stats']) == len(ev.stats) == 12
          and all(abs(a-b) < 1e-10 for a, b in zip(ev.stats, metrics['stats']))
          and metrics['stats'][:3] == [metrics[k] for k in ('AP', 'AP50', 'AP75')], 'COCO metrics')
    check(ev.params.iouThrs[0] == .5, 'unexpected IoU')
    scores, counts = matches(ev.evalImgs, ev.params.areaRng[0])
    record = dict(model=digest(run['model']), outputs_sha256=outputs_sha, predictions_sha256=sha(raw),
                  metrics=metrics, **counts)
    return scores, record


def changes(rows, old, new):
    pairs = Counter((codes[old], codes[new]) for codes in rows)
    same = pairs['H', 'H']
    lost = {s: pairs['H', s] for s in 'NL-'}
    gained = {s: pairs[s, 'H'] for s in 'NL-'}
    a, b = sum(lost.values()), sum(gained.values())
    return dict(gt=len(rows), before=same+a, after=same+b, both=same, neither=len(rows)-same-a-b,
                lost=a, gained=b, lost_to=lost, gained_from=gained)


def compare(images, names, old, new):
    a, b = names.index(old), names.index(new)
    groups = {k: [] for k in ('all', 'small', 'medium', 'large', 'bottle', 'cup')}
    changed = []
    for image_id, rows in images:
        for scale, category, codes in rows:
            check(scale in ('small', 'medium', 'large') and category in ('cup', 'bottle', 'other')
                  and len(codes) == len(names) and set(codes) <= set('HNL-')
                  and codes[0] == codes[1], 'invalid GT state')
            groups['all'].append(codes)
            groups[scale].append(codes)
            if category != 'other':
                groups[category].append(codes)
        d = changes([r[2] for r in rows], a, b)
        if d['lost'] or d['gained']:
            changed.append([image_id, d['lost'], d['gained']])
    result = {k: changes(rows, a, b) for k, rows in groups.items()}
    result['changed_images_id_lost_gained'] = changed
    return result


def summarize(data, frozen):
    names, images = data['order'], data['images']
    check(names in (list(OUTPUTS), list(OUTPUTS)+['candidate']) and set(names) == set(data['runs']),
          'model order')
    check(data['note'] == NOTE and data['truth'] == frozen['eval']['fp16']['truth'], 'metadata')
    digest(data['subset_sha256'])
    held = frozen['split']['held']
    check([i for i, rows in images] == sorted(held) and len(set(held)) == 168
          and not set(held).intersection(frozen['split']['calibration']), 'held images')
    pairs = [('float12', 'float13'), ('float13', 'qdq'), ('fp16', 'mixed')]
    if 'candidate' in names:
        pairs += [('mixed', 'candidate'), ('fp16', 'candidate')]
    result = {a+'_to_'+b: compare(images, names, a, b) for a, b in pairs}
    for j, name in enumerate(names):
        r = data['runs'][name]
        for k in ('model', 'outputs_sha256', 'predictions_sha256'):
            digest(r[k])
        if name in OUTPUTS:
            pin = frozen['eval'][name]
            check(r['outputs_sha256'] == OUTPUTS[name] and r['model'] == pin['model']
                  and r['metrics'] == pin['metrics'], 'archived run changed')
        hits = sum(codes[j] == 'H' for _, rows in images for _, _, codes in rows)
        check(hits + integer(r['false_positive']) + integer(r['ignored']) ==
              integer(r['above']) <= integer(r['metrics']['predictions']), 'detection accounting')
    return result


def run(root, candidate, frozen):
    labels = (root/'fp16'/'instances_subset.json').read_bytes()
    ids = set(frozen['split']['held'])
    images = {i: [] for i in sorted(ids)}
    names = list(OUTPUTS) + (['candidate'] if candidate else [])
    scores, runs = {}, {}
    for name in names:
        folder = candidate if name == 'candidate' else root/name
        scores[name], runs[name] = evaluate(folder, name, frozen, labels, ids)
    annotations = decode(labels)['annotations']
    expected = {a['id'] for a in annotations if not a['iscrowd']}
    check(len({a['id'] for a in annotations}) == len(annotations)
          and all(set(s) == expected for s in scores.values()), 'annotation coverage')
    for a in sorted(annotations, key=lambda a: a['id']):
        if a['id'] in expected:
            codes = ''.join(scores[name][a['id']] for name in names)
            category = {44: 'bottle', 47: 'cup'}.get(a['category_id'], 'other')
            images[a['image_id']].append([size(a['area']), category, codes])
    report = dict(order=names, images=list(images.items()), runs=runs, note=NOTE,
                  truth=frozen['eval']['fp16']['truth'], subset_sha256=sha(labels))
    report['summary'] = summarize(report, frozen)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--root', type=Path)
    src.add_argument('--verify', type=Path)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--out', type=Path)
    opts = parser.parse_args()
    frozen = decode(FROZEN.read_bytes())
    if opts.root and opts.out:
        report = run(opts.root, opts.candidate, frozen)
        with opts.out.open('x', encoding='utf8') as f:
            json.dump(report, f, separators=(',', ':'), allow_nan=False)
            f.write('\n')
    elif opts.verify and not opts.out and not opts.candidate:
        report = decode(opts.verify.read_bytes())
        check(report['summary'] == summarize(report, frozen), 'different summary')
    else:
        parser.error('use --root QB [--candidate EVAL_DIR] --out NEW.json or --verify REPORT')
    print(json.dumps({name: row['all'] for name, row in report['summary'].items()}))
