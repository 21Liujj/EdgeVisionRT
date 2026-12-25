#!/usr/bin/env python3
"""J03 hand keypoint diagnosis against COCO-WholeBody hand ground truth (val2017).

  select    licence-filtered annotated hands, split by image into dev / test
  kpt       keypoint model on truth boxes with preprocessing/ROI variants
  thresholds score-threshold sweep for one variant (choose on dev only)
  det       hand detector recall/precision and end-to-end usable hands

PCK@a: predicted point within a * max(box w, h) of the labelled point (labelled points only).
'valid' uses the model score; a hand is usable for J05 with >=5 valid points.
"""
import argparse
import json
import math
import pathlib
import sys
import time
import zipfile

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'perception'))
from edgevision_perception.roi import Roi, upright_angle
from j03_pose import Runner, hand_detect, hand_keypoints, pose_decode, pose_preprocess, box_iou
from yolo_reference import save, sha

COCO = pathlib.Path.home() / 'jetson-deploy-lab/data/coco/downloads'
ALLOWED_LICENSES = {4, 5, 7, 8}
TIPS = [4, 8, 12, 16, 20]
MIN_LABELLED = 10
MIN_SIDE = 16
MIN_J05 = 5


def select(args):
    data = json.loads(args.annotations.read_text())
    images = {i['id']: i for i in data['images']}
    hands = []
    for a in data['annotations']:
        info = images[a['image_id']]
        if info['license'] not in ALLOWED_LICENSES or a.get('iscrowd'):
            continue
        for side in ('left', 'right'):
            if not a.get(f'{side}hand_valid'):
                continue
            x, y, w, h = a[f'{side}hand_box']
            points = np.array(a[f'{side}hand_kpts'], float).reshape(21, 3)
            if max(w, h) < MIN_SIDE or (points[:, 2] > 0).sum() < MIN_LABELLED:
                continue
            hands.append({'image_id': a['image_id'], 'annotation_id': a['id'], 'side': side,
                          'box': [x, y, x + w, y + h], 'points': points.tolist()})
    ids = sorted({h['image_id'] for h in hands})
    dev_ids = set(ids[::2])
    for h in hands:
        h['split'] = 'dev' if h['image_id'] in dev_ids else 'test'
    save(args.out / 'selection.json', {
        'rule': f'licence 4/5/7/8, {MIN_LABELLED}+ labelled points, box side >= {MIN_SIDE}px; split by image '
                '(alternating sorted ids)', 'annotations_sha256': sha(args.annotations),
        'hands': hands})
    print(f"hands={len(hands)} images={len(ids)} dev={sum(h['split'] == 'dev' for h in hands)} "
          f"test={sum(h['split'] == 'test' for h in hands)}")


class Images:
    def __init__(self):
        self.zip = zipfile.ZipFile(COCO / 'val2017.zip')
        self.cache = {}

    def __call__(self, image_id):
        if image_id not in self.cache:
            data = np.frombuffer(self.zip.read(f'val2017/{image_id:012d}.jpg'), np.uint8)
            self.cache[image_id] = cv2.imdecode(data, 1)
        return self.cache[image_id]


def bgr_keypoints(runner, image, roi):
    """Control only: channel order swapped (rtmlib feeds BGR with the RGB statistics)."""
    return hand_keypoints(runner, image[:, :, ::-1].copy(), roi)


def refine_box(points, scores, box):
    ok = scores >= 0.3
    pts = points[ok] if ok.sum() >= MIN_J05 else points
    lo, hi = pts.min(0), pts.max(0)
    if (hi - lo).min() < 4:
        return box
    return [lo[0], lo[1], hi[0], hi[1]]


def predict(runner, image, box, variant):
    """Returns (points (21,2), scores (21,)) in source pixels."""
    padding = {'pad1.0': 1.0, 'pad1.5': 1.5, 'pad2.0': 2.0, 'pad2.5': 2.5, 'pad3.0': 3.0}.get(variant, 1.25)
    roi = Roi.from_box(box, 256, 256, padding=padding)
    if variant == 'bgr-control':
        return bgr_keypoints(runner, image, roi)
    points, scores = hand_keypoints(runner, image, roi)
    if variant == 'two-pass':
        points2, scores2 = hand_keypoints(runner, image, Roi.from_box(refine_box(points, scores, box), 256, 256))
        return (points2, scores2) if scores2.mean() >= scores.mean() else (points, scores)
    if variant == 'upright':
        angle = upright_angle(points[0], points[9])
        points2, scores2 = hand_keypoints(runner, image, Roi.from_box(box, 256, 256, angle_deg=angle))
        return (points2, scores2) if scores2.mean() >= scores.mean() else (points, scores)
    if variant == 'flip-tta':
        points2, scores2 = hand_keypoints(runner, image, Roi.from_box(box, 256, 256, mirror=True))
        weight = np.maximum(np.stack([scores, scores2], 1), 1e-6)
        merged = (points * weight[:, :1] + points2 * weight[:, 1:]) / weight.sum(1, keepdims=True)
        return merged, (scores + scores2) / 2
    return points, scores


def measure(rows, threshold):
    """rows: list of (error/size (21,), labelled mask (21,), scores (21,), size)."""
    err = np.array([r[0] for r in rows])
    labelled = np.array([r[1] for r in rows])
    scores = np.array([r[2] for r in rows])
    valid = scores >= threshold
    correct = (err <= 0.2) & labelled
    result = {'hands': len(rows),
              'pck@0.1': float(((err <= 0.1) & labelled).sum() / labelled.sum()),
              'pck@0.2': float(correct.sum() / labelled.sum()),
              'epe_over_size_median': float(np.median(err[labelled])),
              'valid_fraction': float(valid.mean()),
              'precision_of_valid@0.2': float((correct & valid).sum() / max((valid & labelled).sum(), 1)),
              'recall_correct_as_valid': float((correct & valid).sum() / max(correct.sum(), 1)),
              'usable_hands(>=5 valid)': float((valid.sum(1) >= MIN_J05).mean()),
              'usable_correct(>=5 correct valid)': float(((valid & correct).sum(1) >= MIN_J05).mean()),
              'fingertip_precision@0.2': float((correct[:, TIPS] & valid[:, TIPS]).sum() /
                                               max((valid[:, TIPS] & labelled[:, TIPS]).sum(), 1)),
              'fingertip_valid_fraction': float(valid[:, TIPS].mean()),
              'wrist_pck@0.2': float(correct[:, 0].sum() / max(labelled[:, 0].sum(), 1))}
    sizes = np.array([r[3] for r in rows])
    buckets = {}
    for name, lo, hi in (('<32', 0, 32), ('32-64', 32, 64), ('64-128', 64, 128), ('>=128', 128, 1e9)):
        mask = (sizes >= lo) & (sizes < hi)
        if mask.any():
            buckets[name] = {'hands': int(mask.sum()),
                             'pck@0.2': float(correct[mask].sum() / labelled[mask].sum()),
                             'usable_correct': float(((valid & correct)[mask].sum(1) >= MIN_J05).mean())}
    result['by_box_px'] = buckets
    return result


def score_rows(hands, images, runner, variant):
    rows, latency = [], []
    for hand in hands:
        image = images(hand['image_id'])
        start = time.perf_counter()
        points, scores = predict(runner, image, hand['box'], variant)
        latency.append((time.perf_counter() - start) * 1000)
        truth = np.array(hand['points'])
        size = max(hand['box'][2] - hand['box'][0], hand['box'][3] - hand['box'][1])
        rows.append((np.linalg.norm(points - truth[:, :2], axis=1) / size, truth[:, 2] > 0, scores, size))
    return rows, latency


def load(args, split):
    hands = [h for h in json.loads((args.out / 'selection.json').read_text())['hands'] if h['split'] == split]
    return hands[:args.limit] if args.limit else hands


def kpt(args):
    hands = load(args, args.split)
    runner = Runner(args.assets / 'rtmpose_hand/end2end.onnx', args.backend, args.assets / 'engines')
    images = Images()
    out = args.out / f'kpt-{args.split}'
    out.mkdir(exist_ok=True)
    for variant in args.variants:
        target = out / f'{variant}.json'
        if target.exists():
            raise SystemExit(f'EXISTS {target}')
        rows, latency = score_rows(hands, images, runner, variant)
        result = {'variant': variant, 'split': args.split, 'threshold': 0.3, **measure(rows, 0.3),
                  'latency_ms_median': float(np.median(latency[5:] or latency)), 'backend': runner.label}
        save(target, result)
        np.savez_compressed(out / f'{variant}.npz', err=np.array([r[0] for r in rows]),
                            labelled=np.array([r[1] for r in rows]), scores=np.array([r[2] for r in rows]),
                            size=np.array([r[3] for r in rows]))
        print(f"{variant:12s} pck@0.2={result['pck@0.2']:.3f} valid={result['valid_fraction']:.3f} "
              f"precision={result['precision_of_valid@0.2']:.3f} usable={result['usable_hands(>=5 valid)']:.3f} "
              f"usable_correct={result['usable_correct(>=5 correct valid)']:.3f} ms={result['latency_ms_median']:.1f}",
              flush=True)


def thresholds(args):
    data = np.load(args.out / f'kpt-{args.split}/{args.variants[0]}.npz')
    rows = list(zip(data['err'], data['labelled'], data['scores'], data['size']))
    table = []
    for t in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5):
        m = measure(rows, t)
        table.append({'threshold': t, **{k: m[k] for k in ('valid_fraction', 'precision_of_valid@0.2',
                                                           'usable_hands(>=5 valid)',
                                                           'usable_correct(>=5 correct valid)')}})
        print(table[-1])
    save(args.out / f'thresholds-{args.split}-{args.variants[0]}.json', table)


# ---------- stability ----------
STRATEGIES = {'baseline pad1.25@0.3': (1.25, 0.3), 'improved pad2.0@0.25': (2.0, 0.25)}
TRANSFORMS = {'rotated+30': {'angle_deg': 30.0}, 'rotated-30': {'angle_deg': -30.0}, 'mirrored': {'mirror': True}}


def stability(args):
    """Paired on truth boxes: validity, repeatability under box/sub-pixel jitter, inverse-mapping consistency.

    Repeatability and consistency compare the model with itself; they are not accuracy.
    """
    hands = [h for h in json.loads(args.selection.read_text())['hands'] if h['split'] == 'test']
    hands = hands[:args.limit] if args.limit else hands
    runner = Runner(args.assets / 'rtmpose_hand/end2end.onnx', args.backend, args.assets / 'engines')
    images = Images()
    report = {'split': 'test', 'hands': len(hands), 'selection_sha256': sha(args.selection), 'seed': args.seed,
              'jitter': {'trials': args.trials, 'box_centre': '+-3% of side', 'box_scale': '+-5%',
                         'image_shift_px': '+-0.5'}, 'backend': runner.label, 'strategies': {}}
    for name, (padding, threshold) in STRATEGIES.items():
        rng = np.random.default_rng(args.seed)  # identical perturbations for both strategies
        rows, spread, tip_spread, trial_usable = [], [], [], []
        consistency = {k: [] for k in TRANSFORMS}
        flicker_points = flicker_hands = 0
        for hand in hands:
            image = images(hand['image_id'])
            x1, y1, x2, y2 = hand['box']
            w, h = x2 - x1, y2 - y1
            truth = np.array(hand['points'])
            labelled = truth[:, 2] > 0
            points, scores = hand_keypoints(runner, image, Roi.from_box(hand['box'], 256, 256, padding=padding))
            rows.append((np.linalg.norm(points - truth[:, :2], axis=1) / max(w, h), labelled, scores, max(w, h)))
            tracks, valid = [], []
            for _ in range(args.trials):
                shift = rng.uniform(-0.5, 0.5, 2)
                cx, cy = np.array([(x1 + x2) / 2, (y1 + y2) / 2]) + rng.uniform(-0.03, 0.03, 2) * (w, h) + shift
                scale = 1 + rng.uniform(-0.05, 0.05)
                moved = cv2.warpAffine(image, np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]),
                                       (image.shape[1], image.shape[0]), borderMode=cv2.BORDER_REPLICATE)
                box = [cx - w * scale / 2, cy - h * scale / 2, cx + w * scale / 2, cy + h * scale / 2]
                moved_points, moved_scores = hand_keypoints(runner, moved,
                                                            Roi.from_box(box, 256, 256, padding=padding))
                tracks.append(moved_points - shift)
                valid.append(moved_scores >= threshold)
            tracks, valid = np.array(tracks), np.array(valid)
            rms = np.sqrt(((tracks - tracks.mean(0)) ** 2).sum(2).mean(0)) / max(w, h)
            spread += rms[labelled].tolist()
            tip_spread += rms[TIPS][labelled[TIPS]].tolist()
            flicker_points += int((valid.any(0) & ~valid.all(0)).sum())
            usable = valid.sum(1) >= MIN_J05
            flicker_hands += bool(usable.any() and not usable.all())
            trial_usable += usable.tolist()
            for transform, kwargs in TRANSFORMS.items():
                roi = Roi.from_box(hand['box'], 256, 256, padding=padding, **kwargs)
                mapped, _ = hand_keypoints(runner, image, roi)
                consistency[transform] += (np.linalg.norm(mapped - points, axis=1) / math.hypot(w, h))[labelled].tolist()
        static = measure(rows, threshold)

        def quantiles(values):
            return {'median': float(np.median(values)), 'p95': float(np.quantile(values, .95)), 'n': len(values)}
        report['strategies'][name] = {
            'threshold': threshold, 'padding': padding,
            **{k: static[k] for k in ('usable_hands(>=5 valid)', 'usable_correct(>=5 correct valid)',
                                      'fingertip_valid_fraction', 'fingertip_precision@0.2',
                                      'precision_of_valid@0.2', 'pck@0.2')},
            'jitter_rms_over_box': quantiles(spread), 'fingertip_jitter_rms_over_box': quantiles(tip_spread),
            'points_with_flickering_validity': flicker_points / (21 * len(hands)),
            'hands_with_flickering_j05_availability': flicker_hands / len(hands),
            'j05_available_over_trials': float(np.mean(trial_usable)),
            'inverse_mapping_over_box_diag': {k: quantiles(v) for k, v in consistency.items()}}
        print(name, json.dumps(report['strategies'][name]), flush=True)
    with (args.out / 'stability-test.json').open('x') as stream:
        json.dump(report, stream, indent=2)


# ---------- detector ----------
def wrist_boxes(people):
    """Proposals from body pose: hand beyond the wrist along the forearm."""
    boxes = []
    for person in people:
        for elbow, wrist in ((7, 9), (8, 10)):
            e, w = np.array(person['keypoints'][elbow]), np.array(person['keypoints'][wrist])
            if w[2] < 0.5 or e[2] < 0.5:
                continue
            forearm = w[:2] - e[:2]
            length = float(np.linalg.norm(forearm))
            if length < 8:
                continue
            center = w[:2] + 0.35 * forearm
            half = 0.45 * length
            boxes.append([center[0] - half, center[1] - half, center[0] + half, center[1] + half])
    return boxes


def det(args):
    hands = load(args, args.split)
    by_image = {}
    for h in hands:
        by_image.setdefault(h['image_id'], []).append(h)
    engines = args.assets / 'engines'
    detector = Runner(args.assets / 'rtmdet_nano/end2end.onnx', 'ort-cpu', engines)
    keypoint = Runner(args.assets / 'rtmpose_hand/end2end.onnx', args.backend, engines)
    pose = Runner(args.pose_onnx, args.backend, engines)
    images = Images()
    out = args.out / f'det-{args.split}'
    out.mkdir(exist_ok=False)
    cache, det_ms = {}, []
    for image_id in by_image:
        image = images(image_id)
        start = time.perf_counter()
        found = hand_detect(detector, image, conf=0.1)
        det_ms.append((time.perf_counter() - start) * 1000)
        x, g = pose_preprocess(image)
        people = [p for p in pose_decode(pose(x)['output0'], g, conf=0.25)]
        cache[image_id] = (found, people)
    save(out / 'detections.json', {str(k): {'detector': v[0], 'wrists': wrist_boxes(v[1])}
                                   for k, v in cache.items()})
    results = []
    for name, conf, use_wrist in (('det0.3', 0.3, False), ('det0.2', 0.2, False), ('det0.1', 0.1, False),
                                  ('det0.3+wrist', 0.3, True), ('wrist-only', 2.0, True)):
        matched, usable, proposals = 0, {'pad1.25@0.3': 0, 'pad2.0@0.25': 0}, 0
        for image_id, truths in by_image.items():
            found, people = cache[image_id]
            boxes = [d['box'] for d in found if d['score'] >= conf]
            if use_wrist:
                boxes += [b for b in wrist_boxes(people) if all(box_iou(b, c) < 0.3 for c in boxes)]
            proposals += len(boxes)
            used = set()
            for hand in truths:
                options = [(box_iou(hand['box'], b), n) for n, b in enumerate(boxes) if n not in used]
                overlap, n = max(options, default=(0, -1))
                if overlap < 0.3:
                    continue
                used.add(n)
                matched += 1
                truth = np.array(hand['points'])
                size = max(hand['box'][2] - hand['box'][0], hand['box'][3] - hand['box'][1])
                for setting in usable:
                    variant, threshold = setting.split('@')
                    points, scores = predict(keypoint, images(image_id), boxes[n], variant)
                    correct = (np.linalg.norm(points - truth[:, :2], axis=1) / size <= 0.2) & (truth[:, 2] > 0)
                    usable[setting] += int((correct & (scores >= float(threshold))).sum() >= MIN_J05)
        row = {'proposals': name, 'truth_hands': len(hands), 'recall@0.3iou': matched / len(hands),
               'proposals_total': proposals,
               'e2e_usable_correct': {k: v / len(hands) for k, v in usable.items()}}
        results.append(row)
        print(row, flush=True)
    save(out / 'report.json', {'split': args.split, 'images': len(by_image), 'rows': results,
                               'detector_ms_median': float(np.median(det_ms)), 'detector_backend': detector.label,
                               'note': 'recall counts only hands meeting the selection rule; extra proposals may be '
                                       'unannotated hands, so precision is not reported'})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('step', choices=('select', 'kpt', 'thresholds', 'det', 'stability'))
    parser.add_argument('--out', type=pathlib.Path, required=True)
    parser.add_argument('--annotations', type=pathlib.Path)
    parser.add_argument('--assets', type=pathlib.Path)
    parser.add_argument('--pose-onnx', type=pathlib.Path)
    parser.add_argument('--split', choices=('dev', 'test'), default='dev')
    parser.add_argument('--backend', choices=('ort-cpu', 'trt-fp16'), default='trt-fp16')
    parser.add_argument('--variants', nargs='+', default=['pad1.25'])
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--selection', type=pathlib.Path, help='selection.json of an earlier run (stability)')
    parser.add_argument('--trials', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    {'select': select, 'kpt': kpt, 'thresholds': thresholds, 'det': det, 'stability': stability}[args.step](args)


if __name__ == '__main__':
    main()
