#!/usr/bin/env python3
"""J04 RTMDet-Ins-tiny (re-implemented network, official weights) on Jetson.

  export  strict checkpoint load -> ONNX -> TensorRT FP16 engine
  eval    ORT CPU vs TensorRT on licensed annotated images: box/mask AP, per-instance
          mask IoU, box-filled vs mask against truth, cross-backend agreement
  track   semi-synthetic occluder sweeping two real same-class objects: ID continuity

Truth is COCO human annotation; predictions never serve as labels.
"""
import argparse
import json
import pathlib
import sys
import time
import zipfile

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'perception'))
from edgevision_perception import rtmdet_ins as ins
from edgevision_perception.tracking import Tracker, box_iou, contact_anchor, mask_iou
from yolo_reference import save, sha

COCO = pathlib.Path.home() / 'jetson-deploy-lab/data/coco/downloads'
SHOW = 0.3
CUP_BOTTLE = {39: 'bottle', 41: 'cup'}


class Model:
    def __init__(self, out, backend):
        self.backend = backend
        onnx = out / 'rtmdet-ins-tiny.onnx'
        if backend == 'ort-cpu':
            import onnxruntime as ort
            self.session = ort.InferenceSession(str(onnx), providers=['CPUExecutionProvider'])
            self.label = f'onnxruntime {ort.__version__} CPUExecutionProvider'
        else:
            from edgevision_perception.trt_runner import Engine, build
            engine = out / f'rtmdet-ins-tiny-{sha(onnx)[:8]}.fp16.engine'
            build(onnx, engine, fp16=True)
            self.engine = Engine(engine)
            self.label = f'TensorRT FP16 engine sha256={sha(engine)[:16]}'

    def __call__(self, bgr):
        x, meta = ins.preprocess(bgr)
        start = time.perf_counter()
        if self.backend == 'ort-cpu':
            outputs = dict(zip(ins.OUTPUT_NAMES, self.session.run(ins.OUTPUT_NAMES, {'input': x})))
        else:
            outputs = self.engine({'input': x})
        infer_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        dets = ins.decode_boxes(outputs)
        shown = [d for d in dets if d['score'] >= SHOW]
        for det, mask in zip(shown, ins.decode_masks(outputs['mask_feat'], shown, meta)):
            det['mask'] = mask
        for det in dets:
            det['box'] = ins.to_source_box(det['box'], meta)
        post_ms = (time.perf_counter() - start) * 1000
        return dets, meta, {'infer_ms': infer_ms, 'post_ms': post_ms}


def export(args):
    import torch
    args.out.mkdir(parents=True, exist_ok=True)
    onnx = args.out / 'rtmdet-ins-tiny.onnx'
    if onnx.exists():
        raise SystemExit('ONNX_EXISTS')
    model = ins.load(args.checkpoint)
    torch.onnx.export(model, torch.zeros(1, 3, 640, 640), str(onnx), input_names=['input'],
                      output_names=ins.OUTPUT_NAMES, opset_version=12, dynamo=False)
    info = {'checkpoint_sha256': sha(args.checkpoint), 'onnx_sha256': sha(onnx), 'strict_load': True,
            'implementation': 'edgevision_perception/rtmdet_ins.py (re-implementation, not mmdet)',
            'license': 'Apache-2.0 (OpenMMLab weights)', 'preprocess': 'BGR keep-ratio 640, pad bottom/right 114',
            'postprocess': 'score>0.05 (masks>0.3), class NMS IoU 0.6, mask threshold 0.5'}
    save(args.out / 'export.json', info)
    Model(args.out, 'trt-fp16')
    print(json.dumps(info, indent=2))


def load_truth(ids):
    with zipfile.ZipFile(COCO / 'annotations_trainval2017.zip') as z:
        data = json.loads(z.read('annotations/instances_val2017.json'))
    images = [i for i in data['images'] if i['id'] in ids]
    subset = {'images': images, 'categories': data['categories'],
              'annotations': [a for a in data['annotations'] if a['image_id'] in ids]}
    return subset, sorted(c['id'] for c in data['categories'])


def licensed_ids(args):
    """The J01 COCO scene images and M3 fixed images: already authorised and annotated."""
    ids = []
    for manifest in args.manifests:
        ids += [r['image_id'] for r in json.loads(manifest.read_text())['records']
                if r['source'] in ('coco_val2017', 'coco')]
    return sorted(set(ids))


def evaluate(args):
    from pycocotools import mask as mask_util
    from pycocotools.coco import COCO as CocoApi
    from pycocotools.cocoeval import COCOeval
    out = args.out / args.name
    out.mkdir(exist_ok=False)
    ids = licensed_ids(args)
    truth, categories = load_truth(set(ids))
    save(out / 'truth.json', truth)
    gt = CocoApi(str(out / 'truth.json'))
    report = {'images': len(ids), 'image_ids': ids, 'backends': {},
              'note': 'small licensed subset for correctness; not dataset accuracy'}
    predictions = {}
    with zipfile.ZipFile(COCO / 'val2017.zip') as z:
        for backend in ('ort-cpu', 'trt-fp16'):
            model = Model(args.out, backend)
            results, rows, timing = [], {}, []
            for image_id in ids:
                bgr = cv2.imdecode(np.frombuffer(z.read(f'val2017/{image_id:012d}.jpg'), np.uint8), 1)
                dets, meta, t = model(bgr)
                timing.append(t)
                rows[image_id] = dets
                for d in dets:
                    x1, y1, x2, y2 = d['box'].tolist()
                    item = {'image_id': image_id, 'category_id': categories[d['class_id']], 'score': d['score'],
                            'bbox': [x1, y1, x2 - x1, y2 - y1]}
                    if 'mask' in d:
                        rle = mask_util.encode(np.asfortranarray(d['mask'].astype(np.uint8)))
                        rle['counts'] = rle['counts'].decode()
                        item['segmentation'] = rle
                    results.append(item)
            predictions[backend] = rows
            save(out / f'instances-{backend}.json', {str(k): [{'class_id': d['class_id'], 'score': d['score'],
                                                               'box': d['box'].tolist()} for d in v]
                                                     for k, v in rows.items()})
            stats = {}
            for kind in ('bbox', 'segm'):
                use = [r for r in results if kind == 'bbox' or 'segmentation' in r]
                if kind == 'segm':
                    use = [{k: v for k, v in r.items() if k != 'bbox'} for r in use]
                save(out / f'{backend}-{kind}.json', use)
                evaluator = COCOeval(gt, gt.loadRes(str(out / f'{backend}-{kind}.json')), kind)
                evaluator.params.imgIds = ids
                evaluator.evaluate()
                evaluator.accumulate()
                evaluator.summarize()
                stats[f'{kind}_AP'] = float(evaluator.stats[0])
                stats[f'{kind}_AP50'] = float(evaluator.stats[1])
            report['backends'][backend] = {**stats, 'label': model.label,
                                           'infer_ms_median': float(np.median([t['infer_ms'] for t in timing[1:]])),
                                           'post_ms_median': float(np.median([t['post_ms'] for t in timing[1:]]))}
    report['mask_vs_box'] = mask_vs_box(gt, predictions['trt-fp16'], categories, out)
    report['consistency_score03'] = agreement(predictions['ort-cpu'], predictions['trt-fp16'])
    save(out / 'report.json', report)
    overlays(out, predictions['trt-fp16'], ids)
    print(json.dumps({k: v for k, v in report.items() if k != 'image_ids'}, indent=2))


def mask_vs_box(gt, rows, categories, out):
    """Matched (same class, box IoU>=0.5) instances: IoU of predicted mask vs filled box against truth."""
    values = []
    for image_id, dets in rows.items():
        annotations = [a for a in gt.imgToAnns[image_id] if not a['iscrowd']]
        used = set()
        for d in sorted((d for d in dets if 'mask' in d), key=lambda d: -d['score']):
            options = []
            for n, a in enumerate(annotations):
                x, y, w, h = a['bbox']
                if n not in used and a['category_id'] == categories[d['class_id']]:
                    options.append((box_iou(d['box'], [x, y, x + w, y + h]), n))
            overlap, n = max(options, default=(0, -1))
            if overlap < 0.5:
                continue
            used.add(n)
            truth = gt.annToMask(annotations[n]).astype(bool)
            filled = np.zeros_like(truth)
            x1, y1, x2, y2 = np.round(d['box']).astype(int)
            filled[y1:y2, x1:x2] = True
            anchor = contact_anchor(d['mask'], d['box'])
            truth_anchor = contact_anchor(truth, d['box'])
            values.append({'image_id': image_id, 'class_id': d['class_id'], 'mask_iou': mask_iou(d['mask'], truth),
                           'box_fill_iou': mask_iou(filled, truth),
                           'anchor_error_px': float(np.hypot(anchor[0] - truth_anchor[0],
                                                             anchor[1] - truth_anchor[1]))})
    save(out / 'instances.json', values)

    def summary(subset):
        if not subset:
            return {'n': 0}
        return {'n': len(subset), 'mask_iou_median': float(np.median([v['mask_iou'] for v in subset])),
                'box_fill_iou_median': float(np.median([v['box_fill_iou'] for v in subset])),
                'anchor_error_px_median': float(np.median([v['anchor_error_px'] for v in subset]))}
    return {'all_matched': summary(values), 'cup_bottle': summary([v for v in values if v['class_id'] in CUP_BOTTLE])}


def agreement(a, b):
    matched, total, ious = 0, 0, []
    for image_id in a:
        ref = [d for d in a[image_id] if d['score'] >= SHOW]
        tgt = [d for d in b[image_id] if d['score'] >= SHOW]
        total += max(len(ref), len(tgt))
        used = set()
        for d in ref:
            options = [(box_iou(d['box'], e['box']), n) for n, e in enumerate(tgt)
                       if n not in used and e['class_id'] == d['class_id']]
            overlap, n = max(options, default=(0, -1))
            if overlap >= 0.95 and abs(d['score'] - tgt[n]['score']) <= 0.05:
                used.add(n)
                matched += 1
                ious.append(mask_iou(d['mask'], tgt[n]['mask']))
    return {'matched': matched, 'max_instances': total, 'mask_iou_median': float(np.median(ious)) if ious else 'NA',
            'mask_iou_min': float(min(ious)) if ious else 'NA'}


def overlays(out, rows, ids):
    folder = out / 'overlay'
    folder.mkdir()
    rng = np.random.default_rng(7)
    with zipfile.ZipFile(COCO / 'val2017.zip') as z:
        for image_id in ids:
            image = cv2.imdecode(np.frombuffer(z.read(f'val2017/{image_id:012d}.jpg'), np.uint8), 1)
            for d in rows[image_id]:
                if 'mask' not in d:
                    continue
                color = rng.integers(60, 255, 3)
                image[d['mask']] = (0.5 * image[d['mask']] + 0.5 * color).astype(np.uint8)
                x1, y1, x2, y2 = d['box'].astype(int)
                cv2.rectangle(image, (x1, y1), (x2, y2), color.tolist(), 1)
                ax, ay = contact_anchor(d['mask'], d['box'])
                cv2.drawMarker(image, (int(ax), int(ay)), (0, 0, 255), cv2.MARKER_CROSS, 8, 2)
            cv2.imwrite(str(folder / f'{image_id}.jpg'), image)


def track(args):
    """A grey occluder sweeps across two real same-class objects in one still image."""
    out = args.out / f'track-{args.image_id}-{args.occluder}'
    out.mkdir(exist_ok=False)
    rng = np.random.default_rng(1225)
    model = Model(args.out, 'trt-fp16')
    with zipfile.ZipFile(COCO / 'val2017.zip') as z:
        base = cv2.imdecode(np.frombuffer(z.read(f'val2017/{args.image_id:012d}.jpg'), np.uint8), 1)
    dets, _, _ = model(base)
    objects = sorted((d for d in dets if d['class_id'] == args.class_id and d['score'] >= SHOW),
                     key=lambda d: -d['score'])[:2]
    if len(objects) != 2:
        raise SystemExit(f'NEED_TWO_OBJECTS found={len(objects)}')
    boxes = sorted((d['box'] for d in objects), key=lambda b: b[0])
    width = max(b[2] - b[0] for b in boxes) * 0.9
    y1, y2 = min(b[1] for b in boxes) - 5, max(b[3] for b in boxes) + 5
    start, stop = boxes[0][0] - width - 10, boxes[1][2] + 10
    tracker = Tracker(max_occlusion_s=1.5)
    frames, identity, dropped = [], {0: [], 1: []}, 0
    total = 90
    for n in range(total):
        x = start + (stop - start) * max(0, min(1, (n - 15) / 60))
        frame = base.copy()
        left, right = max(int(x), 0), min(int(x + width), frame.shape[1])
        top, bottom = max(int(y1), 0), min(int(y2), frame.shape[0])
        if args.occluder == 'grey':
            frame[top:bottom, left:right] = 90
        else:  # textured noise: a flat bottle-shaped rectangle is itself detected as a bottle
            frame[top:bottom, left:right] = rng.integers(0, 256, (bottom - top, max(right - left, 0), 3), np.uint8)
        found, _, _ = model(frame)
        patch = [x, y1, x + width, y2]
        # The synthetic patch itself can be detected; only boxes that essentially coincide with it are dropped.
        artefacts = [d for d in found if d['class_id'] == args.class_id and box_iou(d['box'], patch) > 0.75]
        dropped += len(artefacts)
        states = tracker.update(n / 30, [d for d in found if d['class_id'] == args.class_id and
                                         not any(d is a for a in artefacts)])
        for k, truth in enumerate(boxes):
            seen = [(box_iou(s['box'], truth), s['track_id']) for s in states if s['visible']]
            best = max(seen, default=(0, None))
            identity[k].append(best[1] if best[0] >= 0.5 else None)
        frames.append({'n': n, 'occluder_x': float(x), 'tracks': [{k: v for k, v in s.items()} for s in states]})
        if n % 15 == 0:
            for s in states:
                if s['visible']:
                    bx1, by1, bx2, by2 = map(int, s['box'])
                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
                    cv2.putText(frame, f"id{s['track_id']}", (bx1, max(15, by1 - 3)), 0, .6, (0, 255, 0), 2)
            cv2.imwrite(str(out / f'frame{n:03d}.jpg'), frame)
    result = {}
    for k, series in identity.items():
        seen = [i for i in series if i is not None]
        switches = sum(a != b for a, b in zip(seen, seen[1:]))
        longest, run_length = 0, 0
        for i in series:
            run_length = run_length + 1 if i is None else 0
            longest = max(longest, run_length)
        result[f'object{k}'] = {'visible_frames': len(seen), 'id_switches': switches, 'ids': sorted(set(seen)),
                                'longest_loss_frames': longest,
                                'recovered_same_id': bool(seen) and seen[0] == seen[-1]}
    summary = {'kind': 'semi-synthetic: real image, synthetic occluder, real TensorRT inference',
               'image_id': args.image_id, 'class_id': args.class_id, 'frames': total, 'fps': 30,
               'occluder': args.occluder, 'occluder_detections_removed': dropped, 'objects': result,
               'backend': model.label}
    save(out / 'summary.json', summary)
    save(out / 'frames.json', frames)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    sub = parser.add_subparsers(dest='step', required=True)
    p = sub.add_parser('export')
    p.add_argument('--checkpoint', type=pathlib.Path, required=True)
    p = sub.add_parser('eval')
    p.add_argument('--manifests', type=pathlib.Path, nargs='+', required=True)
    p.add_argument('--name', default='eval', help='output folder under --out')
    p = sub.add_parser('track')
    p.add_argument('--image-id', type=int, default=527784)
    p.add_argument('--class-id', type=int, default=39)
    p.add_argument('--occluder', choices=('grey', 'noise'), default='noise')
    args = parser.parse_args()
    args.out = args.out.resolve()
    {'export': export, 'eval': evaluate, 'track': track}[args.step](args)


if __name__ == '__main__':
    main()
