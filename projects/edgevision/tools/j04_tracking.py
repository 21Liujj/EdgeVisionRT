#!/usr/bin/env python3
"""J04 same-class occlusion recovery study on composited sequences with known identity.

  render  composite real COCO cup/bottle cut-outs (human masks) over tables without them,
          run the real detector once per frame and cache detections + appearance
  eval    replay the cache through tracker variants (and fault injections) and score them

Truth is the compositing itself. Sequences are semi-synthetic: not real desk accuracy.
"""
import argparse
import dataclasses
import json
import math
import pathlib
import sys
import time
import zipfile

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'perception'))
from edgevision_perception.tracking import Tracker, box_iou
from edgevision_perception.tracking_reid import RecoveringTracker, TrackConfig, appearance_of
from yolo_reference import save, sha

COCO = pathlib.Path.home() / 'jetson-deploy-lab/data/coco/downloads'
ALLOWED = {4, 5, 7, 8}
W, H, FPS = 640, 360, 30
CATEGORY = {'cup': (47, 41), 'bottle': (44, 39)}  # COCO category id, model class index
OCCLUDERS = (84, 73, 76, 77)  # book, laptop, keyboard, cell phone


class Assets:
    def __init__(self):
        with zipfile.ZipFile(COCO / 'annotations_trainval2017.zip') as z:
            data = json.loads(z.read('annotations/instances_val2017.json'))
        self.images = {i['id']: i for i in data['images'] if i['license'] in ALLOWED}
        by_image = {}
        for a in data['annotations']:
            by_image.setdefault(a['image_id'], []).append(a)
        self.by_image = by_image
        self.zip = zipfile.ZipFile(COCO / 'val2017.zip')
        def crops(category, min_area):
            found = [a for i in sorted(self.images) for a in by_image.get(i, [])
                     if a['category_id'] == category and not a['iscrowd'] and a['area'] >= min_area
                     and a['bbox'][3] >= 90 and isinstance(a['segmentation'], list)]
            return found
        self.pools = {'cup': crops(47, 6000), 'bottle': crops(44, 4000),
                      'occluder': [a for c in OCCLUDERS for a in crops(c, 8000)]}
        self.backgrounds = [i for i in sorted(self.images)
                            if any(a['category_id'] == 67 for a in by_image.get(i, []))  # dining table
                            and not any(a['category_id'] in (44, 47, 46) for a in by_image.get(i, []))]

    def read(self, image_id):
        return cv2.imdecode(np.frombuffer(self.zip.read(f'val2017/{image_id:012d}.jpg'), np.uint8), 1)

    def cutout(self, annotation, height):
        image = self.read(annotation['image_id'])
        mask = np.zeros(image.shape[:2], np.uint8)
        for polygon in annotation['segmentation']:
            cv2.fillPoly(mask, [np.array(polygon, np.int32).reshape(-1, 2)], 1)
        x, y, w, h = (int(round(v)) for v in annotation['bbox'])
        rgb, alpha = image[y:y + h, x:x + w], mask[y:y + h, x:x + w]
        scale = height / rgb.shape[0]
        size = (max(1, int(rgb.shape[1] * scale)), height)
        return cv2.resize(rgb, size, interpolation=cv2.INTER_LINEAR), \
            cv2.resize(alpha, size, interpolation=cv2.INTER_NEAREST).astype(bool)

    def background(self, image_id):
        image = self.read(image_id)
        h, w = image.shape[:2]
        crop_h = min(h, int(w * H / W))
        top = (h - crop_h) // 2
        return cv2.resize(image[top:top + crop_h], (W, H))


def place(canvas, patch, alpha, cx, bottom):
    """Draws patch with its bottom centre at (cx, bottom); returns the drawn full-frame mask."""
    h, w = alpha.shape
    x0, y0 = int(round(cx - w / 2)), int(round(bottom - h))
    mask = np.zeros((H, W), bool)
    xs0, ys0, xs1, ys1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if xs1 <= xs0 or ys1 <= ys0:
        return mask
    part = alpha[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0]
    canvas[ys0:ys1, xs0:xs1][part] = patch[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0][part]
    mask[ys0:ys1, xs0:xs1] = part
    return mask


def lerp(a, b, t, t0, t1):
    u = min(max((t - t0) / (t1 - t0), 0.0), 1.0)
    return a + (b - a) * u


# Each scenario: object positions(t) -> [(cx, bottom), (cx, bottom)], occluder(t) -> (cx, bottom) or None,
# whether both objects are the same cut-out, and injected detector faults.
def scenario(name):
    base = [(230, 300), (410, 300)]
    spec = {'identical': False, 'objects': lambda t: base, 'occluder': lambda t: None, 'duration': 3.0,
            'faults': None, 'occluder_height': 200}
    if name == 'short_occlusion':
        spec['occluder'] = lambda t: (lerp(60, 580, t, 0.5, 2.5), 330)
    elif name == 'long_occlusion':
        spec['duration'] = 5.0
        spec['occluder'] = lambda t: (lerp(30, 230, t, 0.5, 1.0) if t < 3.3 else lerp(230, -100, t, 3.3, 3.8), 330)
    elif name in ('crossing_distinct', 'crossing_identical'):
        spec['identical'] = name == 'crossing_identical'
        spec['objects'] = lambda t: [(lerp(180, 470, t, 0.5, 2.5), 300), (lerp(470, 180, t, 0.5, 2.5), 290)]
    elif name in ('hidden_swap_distinct', 'hidden_swap_identical'):
        spec['identical'] = name.endswith('identical')
        spec['duration'] = 4.0
        spec['occluder'] = lambda t: (320 if 0.8 <= t < 2.8 else -500, 350)
        spec['occluder_height'] = 280
        spec['objects'] = lambda t: base if t < 1.6 else [base[1], base[0]]
    elif name == 'exit_reenter':
        spec['duration'] = 5.0
        spec['objects'] = lambda t: [(lerp(230, -120, t, 0.8, 1.6) if t < 2.8 else lerp(-120, 230, t, 2.8, 3.6), 300),
                                     base[1]]
    elif name == 'carried_hidden':
        spec['duration'] = 4.0
        spec['occluder'] = lambda t: (lerp(230, 330, t, 1.0, 2.0) if t >= 0.6 and t < 2.6 else -500, 330)
        spec['objects'] = lambda t: [(lerp(230, 330, t, 1.0, 2.0), 300), (520, 300)]
    elif name == 'detector_miss':
        spec['faults'] = 'miss'
    elif name == 'false_positive':
        spec['faults'] = 'false_positive'
    else:
        raise ValueError(name)
    return spec


SCENARIOS = ('short_occlusion', 'long_occlusion', 'crossing_distinct', 'crossing_identical', 'hidden_swap_distinct',
             'hidden_swap_identical', 'exit_reenter', 'carried_hidden', 'detector_miss', 'false_positive')


def render(args):
    from j04_optimize import Pipeline
    from pycocotools import mask as mask_util
    args.out.mkdir(parents=True, exist_ok=False)
    assets = Assets()
    pipeline = Pipeline(args.engine, 'gpu-pre')
    rng = np.random.default_rng(1225)
    plan, used_crops = [], {}

    def detectable(annotation, background_id, class_index):
        """Keep only cut-outs the detector recognises at rest (the study is about identity, not recall)."""
        key = (annotation['id'], background_id)
        if key not in used_crops:
            canvas = assets.background(background_id)
            drawn = place(canvas, *assets.cutout(annotation, 130), 320, 300)
            dets, _ = pipeline(canvas)
            ys, xs = np.nonzero(drawn)
            truth_box = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
            used_crops[key] = any(d['class_id'] == class_index and d['score'] >= 0.5 and
                                  box_iou(d['box'], truth_box) > 0.5 for d in dets)
        return used_crops[key]

    def pick(pool, start, background_id, class_index, exclude=None):
        for offset in range(min(len(pool), 40)):
            candidate = pool[(start + offset) % len(pool)]
            if candidate is not exclude and detectable(candidate, background_id, class_index):
                return candidate
        return None

    for split_index, split in enumerate(('dev', 'test')):
        for instance in range(args.instances):
            kind = ('cup', 'bottle')[instance % 2]
            pool = assets.pools[kind][split_index::2]
            occluders = assets.pools['occluder'][split_index::2]
            backgrounds = assets.backgrounds[split_index::2]
            for s, name in enumerate(SCENARIOS):
                k = instance * len(SCENARIOS) + s
                class_index = CATEGORY[kind][1]
                for shift in range(len(backgrounds)):
                    background_id = backgrounds[(3 * k + 2 + shift) % len(backgrounds)]
                    a = pick(pool, 7 * k + 3, background_id, class_index)
                    if a is None:
                        continue
                    b = a if scenario(name)['identical'] else pick(pool, 11 * k + 17, background_id, class_index, a)
                    if b is not None:
                        break
                else:
                    raise SystemExit(f'NO_DETECTABLE_CUTOUT {split} {kind} {name}')
                if shift:
                    print(f'{split}-{instance}-{name}: skipped {shift} backgrounds without detectable {kind}', flush=True)
                plan.append({'id': f'{split}-{instance}-{name}', 'split': split, 'scenario': name, 'kind': kind,
                             'objects': [a['id'], b['id']], 'annotations': [a, b],
                             'occluder': occluders[(5 * k + 1) % len(occluders)],
                             'background': background_id})
    meta = []
    for item in plan:
        spec = scenario(item['scenario'])
        background = assets.background(item['background'])
        patches = [assets.cutout(a, 130) for a in item['annotations']]
        occ_patch, occ_alpha = assets.cutout(item['occluder'], spec['occluder_height'])
        if occ_alpha.shape[1] < 150:  # wide enough to hide a whole object
            occ_patch = cv2.resize(occ_patch, (150, occ_patch.shape[0]))
            occ_alpha = cv2.resize(occ_alpha.astype(np.uint8), (150, occ_patch.shape[0]),
                                   interpolation=cv2.INTER_NEAREST).astype(bool)
        frames = []
        for n in range(int(spec['duration'] * FPS)):
            t = n / FPS
            canvas = background.copy()
            positions = spec['objects'](t)
            order = sorted(range(2), key=lambda i: positions[i][1])
            drawn = [None, None]
            for i in order:
                drawn[i] = place(canvas, *patches[i], *positions[i])
            full = [int(d.sum()) for d in drawn]
            for i in order:
                for j in order[order.index(i) + 1:]:
                    drawn[i] &= ~drawn[j]
            occluder = None
            position = spec['occluder'](t)
            if position is not None:
                occluder = place(canvas, occ_patch, occ_alpha, *position)
                drawn = [d & ~occluder for d in drawn]
            noise = rng.normal(0, 2, canvas.shape)
            canvas = np.clip(canvas + noise, 0, 255).astype(np.uint8)
            dets, _ = pipeline(canvas)
            wanted = CATEGORY[item['kind']][1]
            found = []
            for d in dets:
                if d['class_id'] != wanted or d['score'] < 0.3:
                    continue
                hist = appearance_of(canvas, d['mask'])
                rle = mask_util.encode(np.asfortranarray(d['mask'].astype(np.uint8)))
                rle['counts'] = rle['counts'].decode()
                on_occluder = float((d['mask'] & occluder).sum() / max(d['mask'].sum(), 1)) if occluder is not None \
                    else 0.0
                found.append({'class_id': wanted, 'score': d['score'], 'box': [float(v) for v in d['box']],
                              'rle': rle, 'hist': None if hist is None else hist.round(6).tolist(),
                              'occluder_fraction': round(on_occluder, 3)})
            truth = []
            for i, mask in enumerate(drawn):
                ys, xs = np.nonzero(mask)
                fraction = mask.sum() / full[i] if full[i] else 0.0
                in_frame = full[i] / max(patches[i][1].sum(), 1)
                truth.append({'object': i, 'visible_fraction': round(float(fraction * min(in_frame, 1.0)), 3),
                              'box': [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
                              if len(xs) else None})
            frames.append({'n': n, 't_s': t, 'detections': found, 'truth': truth})
            if args.keep_frames and item['split'] == 'test' and item['id'].split('-')[1] == '0' and n % 6 == 0:
                folder = args.out / 'frames' / item['id']
                folder.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(folder / f'{n:04d}.jpg'), canvas)
        (args.out / f"{item['id']}.jsonl").write_text(''.join(json.dumps(f) + '\n' for f in frames))
        meta.append({k: v for k, v in item.items() if k != 'annotations'} | {'occluder': item['occluder']['id'],
                                                                           'frames': len(frames)})
        print(item['id'], 'frames', len(frames), flush=True)
    save(args.out / 'plan.json', {'sequences': meta, 'engine_sha256': sha(args.engine), 'detector': 'gpu-pre'})


def inject(frames, fault, kind_class):
    """Deterministic detector faults applied to cached detections (labelled as injected)."""
    rng = np.random.default_rng(7)
    out = []
    for f in frames:
        dets = list(f['detections'])
        if fault == 'miss' and 30 <= f['n'] < 60:
            target = f['truth'][0]['box']
            dets = [d for d in dets if target is None or box_iou(d['box'], target) < 0.3]
        if fault == 'false_positive' and rng.random() < 0.3:
            x, y = rng.uniform(40, 560), rng.uniform(60, 260)
            dets.append({'class_id': kind_class, 'score': float(rng.uniform(0.3, 0.6)),
                         'box': [x, y, x + rng.uniform(30, 70), y + rng.uniform(60, 130)], 'rle': None,
                         'hist': None, 'occluder_fraction': 0.0, 'injected': True})
        out.append({**f, 'detections': dets})
    return out


VARIANTS = {
    'T0-baseline': None,
    'T1-kalman': TrackConfig(mask_cost=False, appearance=False, confirm_hits=1, reid=False),
    'T2-mask': TrackConfig(appearance=False, confirm_hits=1, reid=False),
    'T3-appearance': TrackConfig(confirm_hits=1, reid=False),
    'T4-confirm': TrackConfig(reid=False),
    'T5-reid': TrackConfig(),
    # Designed after inspecting per-scenario results of both splits: not a held-out claim.
    'T6-appearance-gate': TrackConfig(appearance_gate=0.5),
}


def decode_frames(frames):
    from pycocotools import mask as mask_util
    for f in frames:
        for d in f['detections']:
            d['mask'] = mask_util.decode(d['rle']).astype(bool) if d.get('rle') else None
            d['appearance'] = np.array(d['hist'], np.float32) if d.get('hist') else None
    return frames


def run_tracker(name, frames, oracle_filter):
    tracker = Tracker() if VARIANTS[name] is None else RecoveringTracker(VARIANTS[name])
    states, cost = [], []
    for f in frames:
        dets = [d for d in f['detections'] if not (oracle_filter and d['occluder_fraction'] > 0.7)]
        start = time.perf_counter()
        out = tracker.update(f['t_s'] + 1.0, dets)
        cost.append((time.perf_counter() - start) * 1000)
        states.append(out)
    return states, cost


def score(frames, states, identical):
    """Per truth object: matched track ID each frame it is at least half visible."""
    owner, history = {}, {0: [], 1: []}
    counts = {'id_switches': 0, 'wrong_association_frames': 0, 'recovery_opportunities': 0, 'recovered_same_id': 0,
              'recovered_unknown': 0, 'recovered_new_id': 0, 'recovered_wrong_id': 0, 'false_unknown': 0,
              'longest_visible_loss_frames': 0, 'visible_frames': 0, 'matched_frames': 0}
    loss = {0: 0, 1: 0}
    last_id = {0: None, 1: None}
    hidden = {0: 0, 1: 0}
    for f, tracks in zip(frames, states):
        shown = [s for s in tracks if s['visible']]
        for truth in f['truth']:
            i = truth['object']
            visible = truth['visible_fraction'] >= 0.5 and truth['box'] is not None
            if not visible:
                hidden[i] += 1
                continue
            counts['visible_frames'] += 1
            best = max(((box_iou(s['box'], truth['box']), k) for k, s in enumerate(shown)), default=(0, -1))
            state = shown[best[1]] if best[0] >= 0.5 else None
            if state is None:
                loss[i] += 1
                hidden[i] += 1
                counts['longest_visible_loss_frames'] = max(counts['longest_visible_loss_frames'], loss[i])
                continue
            loss[i] = 0
            counts['matched_frames'] += 1
            tid = state['track_id']
            unknown = state.get('identity') == 'unknown'
            if unknown and not identical:
                counts['false_unknown'] += 1
            gap = hidden[i] >= 5 and last_id[i] is not None
            if gap:
                counts['recovery_opportunities'] += 1
                if tid == last_id[i]:
                    counts['recovered_same_id'] += 1
                elif unknown:
                    counts['recovered_unknown'] += 1
                elif tid in owner and owner[tid] != i:
                    counts['recovered_wrong_id'] += 1
                else:
                    counts['recovered_new_id'] += 1
            hidden[i] = 0
            if last_id[i] is not None and tid != last_id[i]:
                counts['id_switches'] += 1
            owner.setdefault(tid, i)
            if owner[tid] != i:
                counts['wrong_association_frames'] += 1
            last_id[i] = tid
            history[i].append((f['n'], tid))
    return counts


def evaluate(args):
    plan = json.loads((args.cache / 'plan.json').read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    rows, per_sequence = [], []
    for split in ('dev', 'test'):
        for oracle in (False, True):
            for name in VARIANTS:
                if oracle and name not in ('T0-baseline', 'T5-reid'):
                    continue
                total, costs = {}, []
                for item in plan['sequences']:
                    if item['split'] != split:
                        continue
                    spec = scenario(item['scenario'])
                    frames = [json.loads(line) for line in (args.cache / f"{item['id']}.jsonl").read_text()
                              .splitlines()]
                    if spec['faults']:
                        frames = inject(frames, spec['faults'], CATEGORY[item['kind']][1])
                    frames = decode_frames(frames)
                    states, cost = run_tracker(name, frames, oracle)
                    counts = score(frames, states, spec['identical'])
                    costs += cost
                    per_sequence.append({'split': split, 'oracle_filter': oracle, 'variant': name,
                                         'sequence': item['id'], **counts})
                    for key, value in counts.items():
                        total[key] = max(total.get(key, 0), value) if key.startswith('longest') else \
                            total.get(key, 0) + value
                rows.append({'split': split, 'oracle_filter': oracle, 'variant': name, **total,
                             'tracker_ms_p50': round(float(np.median(costs)), 3),
                             'tracker_ms_p95': round(float(np.quantile(costs, .95)), 3)})
    save(args.out / 'report.json', {'rows': rows, 'note': 'recovery: object unmatched or <50% visible for >=5 '
                                    'frames then matched again; identical twins may legitimately be UNKNOWN',
                                    'variants': {k: None if v is None else dataclasses.asdict(v)
                                                 for k, v in VARIANTS.items()}})
    (args.out / 'per_sequence.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in per_sequence))
    keys = ['split', 'oracle_filter', 'variant', 'id_switches', 'recovery_opportunities', 'recovered_same_id',
            'recovered_unknown', 'recovered_new_id', 'recovered_wrong_id', 'wrong_association_frames',
            'false_unknown', 'longest_visible_loss_frames', 'matched_frames', 'visible_frames', 'tracker_ms_p95']
    table = '\t'.join(keys) + '\n' + ''.join('\t'.join(str(r[k]) for k in keys) + '\n' for r in rows)
    (args.out / 'report.tsv').write_text(table)
    print(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='step', required=True)
    p = sub.add_parser('render')
    p.add_argument('--engine', type=pathlib.Path, required=True)
    p.add_argument('--out', type=pathlib.Path, required=True)
    p.add_argument('--instances', type=int, default=2)
    p.add_argument('--keep-frames', action='store_true')
    p = sub.add_parser('eval')
    p.add_argument('--cache', type=pathlib.Path, required=True)
    p.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    {'render': render, 'eval': evaluate}[args.step](args)


if __name__ == '__main__':
    main()
