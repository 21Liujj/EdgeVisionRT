#!/usr/bin/env python3
"""J03 person pose (YOLOv8n-Pose) and hand 21 points (RTMDet-nano hand + RTMPose-m hand).

  export   yolov8n-pose.pt -> ONNX (no auto-install) and build TensorRT FP16 engines
  pose     COCO keypoint subset: ORT CPU reference vs TensorRT FP16, OKS AP + consistency
  hands    detector + 21 points on images, with ROI transforms, rotation/mirror/occlusion checks
  sequence semi-synthetic motion of a real hand image: jitter and lag with/without One Euro

Body wrists (COCO 9 left, 10 right) and hand points are kept separate; hand
handedness is taken only from a matched body wrist, otherwise UNKNOWN.
Every record names the backend that actually executed it.
"""
import argparse
import json
import math
import os
import pathlib
import sys
import time
import zipfile

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'perception'))
from edgevision_perception.one_euro import OneEuro
from edgevision_perception.roi import Roi, upright_angle
from yolo_reference import letterbox, save, sha

COCO = pathlib.Path.home() / 'jetson-deploy-lab/data/coco/downloads'
ALLOWED_LICENSES = {4, 5, 7, 8}
KEYPOINT_SCORE = 0.3  # hand point valid threshold (SimCC score)


def nms(boxes, scores, iou_thr):
    order = np.argsort(-scores, kind='stable')
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        lt = np.maximum(boxes[i, :2], boxes[rest, :2])
        rb = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        inter = np.clip(rb - lt, 0, None).prod(1)
        area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
        order = rest[inter / (area(boxes[i]) + area(boxes[rest]) - inter + 1e-9) <= iou_thr]
    return keep


class Runner:
    """One ONNX model on either ORT CPU or a TensorRT FP16 engine."""

    def __init__(self, onnx_path, backend, engine_dir):
        self.backend = backend
        if backend == 'ort-cpu':
            import onnxruntime as ort
            self.session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
            self.inputs = [i.name for i in self.session.get_inputs()]
            self.outputs = [o.name for o in self.session.get_outputs()]
            self.label = f'onnxruntime {ort.__version__} CPUExecutionProvider'
        elif backend == 'trt-fp16':
            from edgevision_perception.trt_runner import Engine, build
            engine = pathlib.Path(engine_dir) / f'{pathlib.Path(onnx_path).stem}-{sha(pathlib.Path(onnx_path))[:8]}.fp16.engine'
            build(onnx_path, engine, fp16=True)
            self.engine = Engine(engine)
            self.label = f'TensorRT FP16 engine sha256={sha(engine)[:16]}'
        else:
            raise ValueError('UNKNOWN_BACKEND')

    def __call__(self, x):
        if self.backend == 'ort-cpu':
            return dict(zip(self.outputs, self.session.run(self.outputs, {self.inputs[0]: x})))
        name = next(n for n in self.engine.names if n not in self.engine.outputs)
        return self.engine({name: x})


# ---------- body pose ----------
def pose_preprocess(bgr):
    chw, g = letterbox(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return chw[None].astype(np.float32) / np.float32(255), g


def pose_decode(raw, g, conf=0.001, iou=0.7, max_det=300):
    p = raw.reshape(56, -1).T
    p = p[p[:, 4] > conf]
    if not len(p):
        return []
    boxes = np.concatenate([p[:, :2] - p[:, 2:4] / 2, p[:, :2] + p[:, 2:4] / 2], 1)
    keep = nms(boxes, p[:, 4], iou)[:max_det]
    out = []
    for i in keep:
        shift = np.array([g['left'], g['top']])
        box = (boxes[i].reshape(2, 2) - shift) / g['scale']
        box = np.clip(box, 0, [g['width'], g['height']])
        kp = p[i, 5:].reshape(17, 3).copy()
        kp[:, :2] = (kp[:, :2] - shift) / g['scale']
        out.append({'box': box.ravel().tolist(), 'score': float(p[i, 4]), 'keypoints': kp.tolist()})
    return out


# ---------- hands ----------
def hand_detect(runner, bgr, conf=0.3):
    h, w = bgr.shape[:2]
    scale = min(320 / w, 320 / h)
    resized = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((320, 320, 3), 114, np.uint8)
    canvas[:resized.shape[0], :resized.shape[1]] = resized
    x = (canvas.astype(np.float32) - [103.53, 116.28, 123.675]) / [57.375, 57.12, 58.395]
    out = runner(x.transpose(2, 0, 1)[None].astype(np.float32))
    dets = out['dets'][0]
    boxes = []
    for d in dets:
        if d[4] >= conf:
            box = np.clip(d[:4] / scale, 0, [w, h, w, h])
            if box[2] - box[0] >= 4 and box[3] - box[1] >= 4:
                boxes.append({'box': box.tolist(), 'score': float(d[4])})
    return sorted(boxes, key=lambda b: -b['score'])


def hand_keypoints(runner, bgr, roi):
    crop = roi.crop(bgr)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
    x = (rgb - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
    out = runner(x.transpose(2, 0, 1)[None].astype(np.float32))
    sx, sy = out['simcc_x'][0], out['simcc_y'][0]
    px, py = sx.argmax(1), sy.argmax(1)
    scores = np.minimum(sx.max(1), sy.max(1))
    points = roi.to_source(np.stack([px, py], 1) / 2.0)  # simcc_split_ratio = 2
    return points, scores


def body_handedness(hand_points, box, people):
    """Nearest body wrist within half the hand box diagonal decides left/right."""
    wrist = hand_points[0]
    size = math.hypot(box[2] - box[0], box[3] - box[1])
    best = None
    for n, person in enumerate(people):
        for index, side in ((9, 'left'), (10, 'right')):
            x, y, v = person['keypoints'][index]
            if v >= 0.5:
                distance = math.hypot(x - wrist[0], y - wrist[1])
                if distance <= 0.5 * size and (best is None or distance < best[0]):
                    best = (distance, side, n)
    if best is None:
        return 'UNKNOWN', None
    return best[1], {'person': best[2], 'wrist_distance_px': round(best[0], 1)}


def analyse_image(models, bgr, source, max_hands=4):
    records = []
    timing = {}
    t = time.perf_counter()
    boxes = hand_detect(models['det'], bgr)[:max_hands]
    timing['detector_ms'] = (time.perf_counter() - t) * 1000
    x, g = pose_preprocess(bgr)
    people = [p for p in pose_decode(models['pose'](x)['output0'], g, conf=0.25) if p['score'] > 0.25]
    for n, det in enumerate(boxes):
        t = time.perf_counter()
        roi = Roi.from_box(det['box'], 256, 256)
        points, scores = hand_keypoints(models['hand'], bgr, roi)
        keypoint_ms = (time.perf_counter() - t) * 1000
        side, evidence = body_handedness(points, det['box'], people)
        records.append({'source': source, 'hand_index': n, 'detector_box': det['box'], 'detector_score': det['score'],
                        'handedness': side, 'handedness_source': 'body_wrist_match' if evidence else 'none',
                        'handedness_evidence': evidence, 'keypoints': [[float(a), float(b), float(s)] for (a, b), s
                                                                        in zip(points, scores)],
                        'valid': (scores >= KEYPOINT_SCORE).tolist(), 'roi': roi.record(),
                        'keypoint_ms': keypoint_ms, **timing})
    return records, people


def transform_checks(models, bgr, record):
    """Re-run the same hand through rotated and mirrored ROIs; differences after inverse mapping."""
    base = np.array([k[:2] for k in record['keypoints']])
    box = record['detector_box']
    size = math.hypot(box[2] - box[0], box[3] - box[1])
    variants = {'rotated+30': dict(angle_deg=30.0), 'rotated-30': dict(angle_deg=-30.0),
                'mirrored': dict(mirror=True),
                'upright': dict(angle_deg=upright_angle(base[0], base[9]))}
    result = {}
    for name, kwargs in variants.items():
        roi = Roi.from_box(box, 256, 256, **kwargs)
        points, scores = hand_keypoints(models['hand'], bgr, roi)
        both = (np.array(record['valid'])) & (scores >= KEYPOINT_SCORE)
        delta = np.linalg.norm(points - base, axis=1)[both]
        result[name] = {'angle_deg': roi.angle_deg, 'common_valid': int(both.sum()),
                        'median_px': float(np.median(delta)) if len(delta) else 'NA',
                        'p90_px': float(np.quantile(delta, .9)) if len(delta) else 'NA',
                        'median_over_box_diag': float(np.median(delta) / size) if len(delta) else 'NA'}
    return result


def occlusion_check(models, bgr, record):
    """Paint over the fingertips side of the hand; report score changes inside/outside the patch."""
    base = np.array([k[:2] for k in record['keypoints']])
    roi = Roi(**{k: v for k, v in record['roi'].items() if k != 'source_to_crop'})
    tips = base[[4, 8, 12, 16, 20]]
    x1, y1 = tips.min(0) - 6
    x2, y2 = tips.max(0) + 6
    occluded = bgr.copy()
    cv2.rectangle(occluded, (int(x1), int(y1)), (int(x2), int(y2)), (128, 128, 128), -1)
    points, scores = hand_keypoints(models['hand'], occluded, roi)
    inside = (base[:, 0] >= x1) & (base[:, 0] <= x2) & (base[:, 1] >= y1) & (base[:, 1] <= y2)
    before = np.array([k[2] for k in record['keypoints']])
    return {'patch': [float(x1), float(y1), float(x2), float(y2)], 'points_inside': int(inside.sum()),
            'inside_invalid_before': int((before[inside] < KEYPOINT_SCORE).sum()),
            'inside_flagged_invalid': int((scores[inside] < KEYPOINT_SCORE).sum()),
            'inside_median_score': [float(np.median(before[inside])), float(np.median(scores[inside]))]
            if inside.any() else 'NA',
            'outside_median_score': [float(np.median(before[~inside])), float(np.median(scores[~inside]))]
            if (~inside).any() else 'NA'}


def load_models(assets, onnx_pose, backend):
    engines = assets / 'engines'
    engines.mkdir(exist_ok=True)
    return {'det': Runner(assets / 'rtmdet_nano/end2end.onnx', 'ort-cpu', engines),  # NMS in graph
            'hand': Runner(assets / 'rtmpose_hand/end2end.onnx', backend, engines),
            'pose': Runner(onnx_pose, backend, engines)}


def export(args):
    os.environ['YOLO_AUTOINSTALL'] = 'False'  # never let ultralytics install packages
    from ultralytics import YOLO
    work = args.out / 'export'
    work.mkdir(parents=True, exist_ok=False)
    weights = work / 'yolov8n-pose.pt'
    weights.write_bytes((args.assets / 'yolov8n-pose.pt').read_bytes())
    onnx_path = pathlib.Path(YOLO(str(weights)).export(format='onnx', imgsz=640, opset=12, simplify=False,
                                                       dynamic=False))
    import onnx
    model = onnx.load(str(onnx_path))
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in list(model.graph.input) + list(model.graph.output)}
    info = {'weights_sha256': sha(weights), 'onnx': str(onnx_path), 'onnx_sha256': sha(onnx_path),
            'io': shapes, 'license': 'AGPL-3.0 (ultralytics)', 'opset': 12,
            'preprocess': 'RGB letterbox 640 pad 114, /255 NCHW (same as M3)'}
    save(args.out / 'export.json', info)
    print(json.dumps(info, indent=2))


# ---------- pose evaluation ----------
def select_pose_images(annotations, count):
    images = {i['id']: i for i in annotations['images']}
    chosen = []
    by_image = {}
    for a in annotations['annotations']:
        by_image.setdefault(a['image_id'], []).append(a)
    for image_id in sorted(by_image):
        anns = by_image[image_id]
        if images[image_id]['license'] in ALLOWED_LICENSES and \
                any(a['num_keypoints'] >= 8 and not a['iscrowd'] for a in anns):
            chosen.append(images[image_id])
        if len(chosen) == count:
            break
    return chosen


def pose(args):
    from pycocotools.coco import COCO as CocoApi
    from pycocotools.cocoeval import COCOeval
    out = args.out / f'pose-{args.count}'
    out.mkdir(parents=True, exist_ok=False)
    onnx_path = pathlib.Path(json.loads((args.out / 'export.json').read_text())['onnx'])
    with zipfile.ZipFile(COCO / 'annotations_trainval2017.zip') as z:
        ann_path = out / 'person_keypoints_val2017.json'
        ann_path.write_bytes(z.read('annotations/person_keypoints_val2017.json'))
    annotations = json.loads(ann_path.read_text())
    images = select_pose_images(annotations, args.count)
    save(out / 'selection.json', {'rule': 'license 4/5/7/8, >=1 person with >=8 labelled keypoints, ascending id',
                                  'image_ids': [i['id'] for i in images]})
    gt = CocoApi(str(ann_path))
    engines = args.assets / 'engines'
    engines.mkdir(exist_ok=True)
    detections = {}
    with zipfile.ZipFile(COCO / 'val2017.zip') as z:
        for backend in ('ort-cpu', 'trt-fp16'):
            runner = Runner(onnx_path, backend, engines)
            results, latencies, rows = [], [], {}
            for info in images:
                bgr = cv2.imdecode(np.frombuffer(z.read('val2017/' + info['file_name']), np.uint8), 1)
                x, g = pose_preprocess(bgr)
                t = time.perf_counter()
                raw = runner(x)['output0']
                latencies.append((time.perf_counter() - t) * 1000)
                dets = pose_decode(raw, g)
                rows[info['id']] = dets
                for d in dets:
                    x1, y1, x2, y2 = d['box']
                    results.append({'image_id': info['id'], 'category_id': 1, 'score': d['score'],
                                    'bbox': [x1, y1, x2 - x1, y2 - y1],
                                    'keypoints': [v for k in d['keypoints'] for v in k]})
            save(out / f'results-{backend}.json', results)
            evaluator = COCOeval(gt, gt.loadRes(str(out / f'results-{backend}.json')), 'keypoints')
            evaluator.params.imgIds = [i['id'] for i in images]
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
            detections[backend] = {'rows': rows, 'AP': float(evaluator.stats[0]), 'AP50': float(evaluator.stats[1]),
                                   'latency_ms_median': float(np.median(latencies[1:])), 'backend': runner.label}
    matched, total, deltas = 0, 0, []
    for info in images:
        ref = [d for d in detections['ort-cpu']['rows'][info['id']] if d['score'] >= .25]
        tgt = [d for d in detections['trt-fp16']['rows'][info['id']] if d['score'] >= .25]
        total += max(len(ref), len(tgt))
        used = set()
        for d in ref:
            box = np.array(d['box'])
            for n, e in enumerate(tgt):
                if n not in used and np.abs(box - e['box']).max() < 3 and abs(d['score'] - e['score']) < .05:
                    used.add(n)
                    matched += 1
                    kp_a, kp_b = np.array(d['keypoints']), np.array(e['keypoints'])
                    visible = kp_a[:, 2] >= .5
                    deltas += np.linalg.norm(kp_a[visible, :2] - kp_b[visible, :2], axis=1).tolist()
                    break
    report = {'images': len(images), 'onnx_sha256': sha(onnx_path),
              'note': 'AP on a fixed licensed subset only; not full val2017',
              'backends': {k: {kk: v[kk] for kk in ('AP', 'AP50', 'latency_ms_median', 'backend')}
                           for k, v in detections.items()},
              'consistency_score025': {'matched_people': matched, 'max_people': total,
                                       'visible_kp_delta_px_p95': float(np.quantile(deltas, .95)) if deltas else 'NA',
                                       'visible_kp_delta_px_max': max(deltas) if deltas else 'NA'}}
    save(out / 'report.json', report)
    print(json.dumps(report, indent=2))


# ---------- hands ----------
def select_hand_images(count):
    """Large people with both wrists labelled, licence filtered; hands get enough pixels."""
    with zipfile.ZipFile(COCO / 'annotations_trainval2017.zip') as z:
        annotations = json.loads(z.read('annotations/person_keypoints_val2017.json'))
    images = {i['id']: i for i in annotations['images']}
    candidates = []
    for a in annotations['annotations']:
        info = images[a['image_id']]
        k = a['keypoints']
        if info['license'] in ALLOWED_LICENSES and not a['iscrowd'] and k[9 * 3 + 2] == 2 and k[10 * 3 + 2] == 2 \
                and a['bbox'][3] >= 0.7 * info['height'] and a['bbox'][2] >= 0.3 * info['width']:
            candidates.append((a['image_id'], k[9 * 3:9 * 3 + 2], k[10 * 3:10 * 3 + 2]))
    chosen = {}
    for image_id, left, right in sorted(candidates):
        chosen.setdefault(image_id, []).append({'left': left, 'right': right})
        if len(chosen) > count:
            chosen.pop(image_id)
            break
    return images, chosen


def hands(args):
    out = args.out / f'hands-{args.backend}'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'overlay').mkdir()
    onnx_pose = pathlib.Path(json.loads((args.out / 'export.json').read_text())['onnx'])
    models = load_models(args.assets, onnx_pose, args.backend)
    images, wrists = select_hand_images(args.count)
    wanted = sorted(wrists) + [284991, 63047, 284764]  # J01 hand-holding-cup images as natural occlusion
    records, checks, occlusions, wrist_errors = [], [], [], []
    with zipfile.ZipFile(COCO / 'val2017.zip') as z, zipfile.ZipFile(COCO / 'annotations_trainval2017.zip') as a:
        person = json.loads(a.read('annotations/person_keypoints_val2017.json'))
        all_images = {i['id']: i for i in person['images']}
        inst = {i['id']: i for i in json.loads(a.read('annotations/instances_val2017.json'))['images']}
        for image_id in wanted:
            info = all_images.get(image_id) or inst[image_id]
            if info['license'] not in ALLOWED_LICENSES:
                raise ValueError(f'LICENSE_NOT_ALLOWED {image_id}')
            data = z.read('val2017/' + info['file_name'])
            bgr = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
            source = {'image_id': image_id, 'file_sha256': __import__('hashlib').sha256(data).hexdigest(),
                      'license': info['license']}
            found, people = analyse_image(models, bgr, source)
            for record in found:
                record['keypoint_backend'] = models['hand'].label
                record['detector_backend'] = models['det'].label
                checks.append({'image_id': image_id, 'hand_index': record['hand_index'],
                               **transform_checks(models, bgr, record)})
                occlusions.append({'image_id': image_id, 'hand_index': record['hand_index'],
                                   **occlusion_check(models, bgr, record)})
                for annotated in wrists.get(image_id, []):
                    size = math.hypot(record['detector_box'][2] - record['detector_box'][0],
                                      record['detector_box'][3] - record['detector_box'][1])
                    for side in ('left', 'right'):
                        d = math.dist(record['keypoints'][0][:2], annotated[side])
                        if d <= size:
                            wrist_errors.append({'image_id': image_id, 'hand_index': record['hand_index'],
                                                 'annotated_side': side, 'predicted_side': record['handedness'],
                                                 'error_px': d, 'error_over_box_diag': d / size})
            records += found
            canvas = bgr.copy()
            for record in found:
                x1, y1, x2, y2 = map(int, record['detector_box'])
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 1)
                cv2.putText(canvas, record['handedness'], (x1, max(12, y1 - 4)), 0, 0.5, (0, 255, 0), 1)
                for (px, py, _), ok in zip(record['keypoints'], record['valid']):
                    cv2.circle(canvas, (int(px), int(py)), 2, (0, 0, 255) if ok else (0, 255, 255), -1)
            cv2.imwrite(str(out / 'overlay' / f'{image_id}.jpg'), canvas)
            print(f'{image_id}: hands={len(found)} people={len(people)}', flush=True)
    (out / 'hands.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    summary = {'images': len(wanted), 'hands': len(records),
               'selection': f'{args.count} license-filtered large-person images + J01 occlusion 284991/63047/284764',
               'handedness': {s: sum(r['handedness'] == s for r in records) for s in ('left', 'right', 'UNKNOWN')},
               'valid_points_per_hand_median': float(np.median([sum(r['valid']) for r in records])) if records else 'NA',
               'keypoint_ms_median': float(np.median([r['keypoint_ms'] for r in records[1:]])) if records[1:] else 'NA',
               'detector_backend': models['det'].label, 'keypoint_backend': models['hand'].label,
               'pose_backend': models['pose'].label,
               'wrist_vs_coco_truth': {'pairs': len(wrist_errors),
                                       'median_over_box_diag': float(np.median([w['error_over_box_diag']
                                                                                for w in wrist_errors]))
                                       if wrist_errors else 'NA',
                                       'side_agree': sum(w['annotated_side'] == w['predicted_side']
                                                         for w in wrist_errors),
                                       'side_disagree': sum(w['predicted_side'] not in (w['annotated_side'], 'UNKNOWN')
                                                            for w in wrist_errors)},
               'transform_median_over_diag': {name: float(np.median([c[name]['median_over_box_diag'] for c in checks
                                                                     if c[name]['median_over_box_diag'] != 'NA']))
                                              for name in ('rotated+30', 'rotated-30', 'mirrored', 'upright')}
               if checks else 'NA',
               'occlusion': {'hands': len(occlusions),
                             'points_inside': sum(o['points_inside'] for o in occlusions),
                             'inside_invalid_before': sum(o['inside_invalid_before'] for o in occlusions),
                             'inside_flagged_invalid': sum(o['inside_flagged_invalid'] for o in occlusions)},
               'note': 'No 21-point ground truth: transform/occlusion numbers are consistency, not PCK'}
    save(out / 'checks.json', {'transforms': checks, 'occlusion': occlusions, 'wrists': wrist_errors})
    save(out / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


# ---------- sequence ----------
def box_iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0


def motion(n):
    """Known camera-plane translation: still 1 s, 120 px/s for 1 s, still 1 s at 30 FPS."""
    t = n / 30
    return np.array([min(max(t - 1.0, 0.0), 1.0) * 120.0, 0.0])


def lag_ms(times, track, truth_fn, lo, hi):
    """Delay d minimising |track(t) - truth(t-d)| over the moving segment (1 ms grid)."""
    mask = (times >= lo) & (times < hi)
    delays = np.arange(0, 0.251, 0.001)
    errors = [np.mean(np.abs(track[mask] - np.array([truth_fn(t - d)[0] for t in times[mask]]))) for d in delays]
    return float(delays[int(np.argmin(errors))] * 1000)


def sequence(args):
    out = args.out / f'sequence-{args.backend}'
    out.mkdir(parents=True, exist_ok=False)
    onnx_pose = pathlib.Path(json.loads((args.out / 'export.json').read_text())['onnx'])
    models = load_models(args.assets, onnx_pose, args.backend)
    records = [json.loads(line) for line in (args.out / f'hands-{args.backend}/hands.jsonl').read_text().splitlines()]
    best = max(records, key=lambda r: (sum(r['valid']), (r['detector_box'][2] - r['detector_box'][0]) *
                                       (r['detector_box'][3] - r['detector_box'][1])))
    with zipfile.ZipFile(COCO / 'val2017.zip') as z:
        bgr = cv2.imdecode(np.frombuffer(z.read(f"val2017/{best['source']['image_id']:012d}.jpg"), np.uint8), 1)
    h, w = bgr.shape[:2]
    bgr = cv2.copyMakeBorder(bgr, 0, 0, 0, 160, cv2.BORDER_REPLICATE)  # room for the motion
    rng = np.random.default_rng(1225)
    box = np.array(best['detector_box'])
    times, raw, valid, frames, missed = [], [], [], [], 0
    for n in range(90):
        shift = motion(n)
        jitter = rng.uniform(-0.5, 0.5, 2)
        matrix = np.float32([[1, 0, shift[0] + jitter[0]], [0, 1, jitter[1]]])
        frame = cv2.warpAffine(bgr, matrix, (bgr.shape[1], h), borderMode=cv2.BORDER_REPLICATE)
        frame = np.clip(frame + rng.normal(0, 4, frame.shape), 0, 255).astype(np.uint8)
        # Detect every frame and associate by IoU; keep the previous box if the detector misses.
        candidates = [(box_iou(box, d['box']), d['box']) for d in hand_detect(models['det'], frame, conf=0.2)]
        overlap, detected = max(candidates, default=(0, None))
        if overlap >= 0.3:
            box = np.array(detected)
        else:
            missed += 1
        points, scores = hand_keypoints(models['hand'], frame, Roi.from_box(box, 256, 256))
        ok = scores >= KEYPOINT_SCORE
        times.append(n / 30)
        raw.append(points)
        valid.append(ok)
        frames.append({'n': n, 't_s': n / 30, 'true_shift_px': float(shift[0]), 'valid': int(ok.sum()),
                       'detector_iou': float(overlap), 'box': box.tolist()})
    times, raw, valid = np.array(times), np.array(raw), np.array(valid)
    filt = OneEuro(args.min_cutoff, args.beta, max_gap_s=0.2)
    filtered = np.array([filt(t, p, v) for t, p, v in zip(times, raw, valid)])
    stable = valid.mean(0) >= 0.9
    if stable.sum() < 3:
        raise SystemExit(f'TOO_FEW_STABLE_POINTS {int(stable.sum())}')
    masked = lambda series: np.ma.array(series[:, stable], mask=~np.repeat(valid[:, stable, None], 2, axis=2))
    reference = masked(raw)[5:30].mean(0)
    truth_x = lambda t: np.array([motion(t * 30)[0], 0])
    results = {}
    for name, series in (('raw', raw), ('one_euro', filtered)):
        relative = masked(series) - reference  # per point displacement from its still position
        still = relative[5:30]
        track_x = np.ma.median(relative[:, :, 0], axis=1).filled(np.nan)
        if np.isnan(track_x[30:66]).any():
            raise SystemExit('MOVING_SEGMENT_HAS_FRAMES_WITHOUT_STABLE_POINTS')
        results[name] = {'still_jitter_rms_px': float(np.ma.sqrt(((still - still.mean(0)) ** 2).mean())),
                         'lag_ms_moving': lag_ms(times, track_x, truth_x, 1.0, 2.2),
                         'moving_error_px_mean': float(np.mean(np.abs(track_x[30:60] -
                                                                       [motion(n)[0] for n in range(30, 60)])))}
    report = {'kind': 'semi-synthetic: real COCO hand, synthetic translation + pixel noise, real inference',
              'image_id': best['source']['image_id'], 'frames': 90, 'fps': 30, 'stable_points': int(stable.sum()),
              'detector_missed_frames': missed,
              'valid_points_per_frame_median': float(np.median(valid.sum(1))),
              'filter': {'min_cutoff': args.min_cutoff, 'beta': args.beta}, 'results': results,
              'detector_backend': models['det'].label, 'keypoint_backend': models['hand'].label}
    save(out / 'report.json', report)
    save(out / 'frames.json', frames)
    np.savez_compressed(out / 'tracks.npz', times=times, raw=raw, filtered=filtered, valid=valid)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--assets', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    sub = parser.add_subparsers(dest='step', required=True)
    sub.add_parser('export')
    p = sub.add_parser('pose')
    p.add_argument('--count', type=int, default=100)
    for name in ('hands', 'sequence'):
        p = sub.add_parser(name)
        p.add_argument('--backend', choices=('ort-cpu', 'trt-fp16'), default='trt-fp16')
        if name == 'hands':
            p.add_argument('--count', type=int, default=12)
        else:
            p.add_argument('--min-cutoff', type=float, default=1.0)
            p.add_argument('--beta', type=float, default=0.02)
    args = parser.parse_args()
    args.assets = args.assets.resolve()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    {'export': export, 'pose': pose, 'hands': hands, 'sequence': sequence}[args.step](args)


if __name__ == '__main__':
    main()
