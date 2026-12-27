#!/usr/bin/env python3
"""J03-J05 continuous offline pipeline.

input -> hand detector -> 21 points -> instance segmentation -> tracker -> hand/object association
-> FSM (box and mask distance, side by side) -> events

  compose   semi-synthetic hand-moves-cup sequence from real cut-outs (script = fixture truth)
  run       --images DIR | --video FILE, real model inference on every frame
  replay    --cache frames.jsonl, re-run tracking/association/FSM from saved intermediate results,
            optionally with one labelled --fault injected into those results
Outputs: frames.jsonl tracks.jsonl events.jsonl rejects.jsonl summary.json (run also overlay.mp4)
Timestamps of offline input are frame_index / fps, not camera time.
No action ground truth exists for real interaction: events are behaviour, not accuracy.
"""
import argparse
import json
import math
import pathlib
import sys
import time
import zipfile
from contextlib import ExitStack, contextmanager
from itertools import chain, islice

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'perception'))
from edgevision_perception.interaction import InteractionMachine, hand_geometry, hand_object_distance, \
    suppress_duplicate_hands
from edgevision_perception.roi import Roi
from edgevision_perception.tracking import box_iou
from edgevision_perception.tracking_reid import RecoveringTracker, appearance_of
from yolo_reference import save, sha

NAMES = {0: 'person', 39: 'bottle', 41: 'cup'}
MANIPULABLE = (39, 41)
COCO = pathlib.Path.home() / 'jetson-deploy-lab/data/coco/downloads'


def rle_encode(mask):
    from pycocotools import mask as mask_util
    rle = mask_util.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle['counts'] = rle['counts'].decode()
    return rle


def rle_decode(rle):
    from pycocotools import mask as mask_util
    return mask_util.decode(rle).astype(bool)


class HandTracker:
    """Hand IDs by box IoU over time; a gap longer than max_gap_s yields a new ID."""

    def __init__(self, max_gap_s=0.5):
        self.max_gap_s, self.tracks, self.next_id = max_gap_s, {}, 1

    def update(self, t_s, boxes):
        self.tracks = {k: v for k, v in self.tracks.items() if t_s - v[1] <= self.max_gap_s}
        ids = [None] * len(boxes)
        pairs = sorted(((box_iou(box, tbox), n, k) for n, box in enumerate(boxes)
                        for k, (tbox, _) in self.tracks.items()), reverse=True)
        used = set()
        for overlap, n, k in pairs:
            if overlap > 0.2 and ids[n] is None and k not in used:
                ids[n] = k
                used.add(k)
        for n, box in enumerate(boxes):
            if ids[n] is None:
                ids[n] = f'h{self.next_id}'
                self.next_id += 1
            self.tracks[ids[n]] = (box, t_s)
        return ids


class Perception:
    def __init__(self, args):
        from j03_pose import Runner
        from j04_optimize import Pipeline
        engines = args.assets / 'engines'
        engines.mkdir(exist_ok=True)
        if args.det_engine:
            from j03_detector_trt import SubgraphDetector
            self.det = SubgraphDetector(args.det_engine)
        else:
            self.det = Runner(args.assets / 'rtmdet_nano/end2end.onnx', 'ort-cpu', engines)
        self.kpt = Runner(args.assets / 'rtmpose_hand/end2end.onnx', 'trt-fp16', engines)
        self.pose = Runner(args.wrist_pose, 'trt-fp16', engines) if args.wrist_pose else None
        self.seg = Pipeline(args.seg_engine, 'gpu-pre')
        self.keypoint_threshold, self.padding = args.keypoint_threshold, args.hand_padding
        self.det_threshold = args.det_threshold
        self.labels = {'hand_detector': self.det.label, 'keypoints': self.kpt.label,
                       'wrist_proposals': self.pose.label if self.pose else 'off',
                       'segmentation': f'TensorRT + GPU post, engine sha256={sha(args.seg_engine)[:16]}',
                       'det_threshold': self.det_threshold, 'hand_padding': self.padding,
                       'keypoint_threshold': self.keypoint_threshold}

    def _proposals(self, image, ms):
        from j03_pose import hand_detect, pose_decode, pose_preprocess
        start = time.perf_counter()
        boxes = [{'box': d['box'], 'score': d['score'], 'source': 'detector'}
                 for d in hand_detect(self.det, image, conf=self.det_threshold)[:2]]
        ms['hand_detect'] = (time.perf_counter() - start) * 1000
        if self.pose:
            from j03_eval import wrist_boxes
            start = time.perf_counter()
            x, g = pose_preprocess(image)
            for b in wrist_boxes(pose_decode(self.pose(x)['output0'], g, conf=0.25)):
                if len(boxes) < 4 and all(box_iou(b, c['box']) < 0.3 for c in boxes):
                    boxes.append({'box': [float(v) for v in b], 'score': None, 'source': 'wrist'})
            ms['wrist_pose'] = (time.perf_counter() - start) * 1000
        return boxes

    def __call__(self, image):
        from j03_pose import hand_keypoints
        ms = {}
        boxes = self._proposals(image, ms)
        start = time.perf_counter()
        hands = []
        for det in boxes:
            roi = Roi.from_box(det['box'], 256, 256, padding=self.padding)
            points, scores = hand_keypoints(self.kpt, image, roi)
            hands.append({'box': det['box'], 'det_score': det['score'], 'source': det['source'],
                          'keypoints': [[round(float(x), 2), round(float(y), 2), round(float(s), 4)]
                                        for (x, y), s in zip(points, scores)],
                          'valid': (scores >= self.keypoint_threshold).tolist()})
        ms['keypoints'] = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        dets, _ = self.seg(image)
        ms['segmentation'] = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        objects = []
        for d in dets:
            if d['class_id'] not in MANIPULABLE or d['score'] < 0.3:
                continue
            hist = appearance_of(image, d['mask'])
            objects.append({'class_id': d['class_id'], 'score': round(d['score'], 4),
                            'box': [round(float(v), 2) for v in d['box']], 'mask': rle_encode(d['mask']),
                            'appearance': None if hist is None else [round(float(v), 6) for v in hist]})
        ms['encode'] = (time.perf_counter() - start) * 1000
        return hands, objects, ms


class Fusion:
    """Tracking, association and the two FSMs; deterministic given cached perception."""

    def __init__(self, hand_dedup=0.7):
        self.streams, self.hand_dedup = {}, hand_dedup
        self.machines = {g: InteractionMachine(geometry=g) for g in ('box', 'mask')}

    def step(self, record):
        key = (record['session'], record['generation'])
        rejects, events = [], []
        # The FSM owns stale-session/generation rejection; tracker state follows accepted frames only.
        probe = self.machines['box']._stale(record)
        if probe is None and key in self.streams and record['t_s'] <= self.streams[key]['time']:
            probe = 'DUPLICATE_OR_LATE_FRAME'
        if probe:
            return None, [], [{'frame_id': record.get('frame_id'), 'session': record.get('session'),
                               'generation': record.get('generation'), 't_s': record.get('t_s'), 'reason': probe}]
        if key not in self.streams:
            self.streams[key] = {'tracker': RecoveringTracker(), 'hands': HandTracker(), 'time': -1.0}
        stream = self.streams[key]
        stream['time'] = record['t_s']
        kept, nested = suppress_duplicate_hands(record['hands'], self.hand_dedup)
        rejects += [{'frame_id': record['frame_id'], 't_s': record['t_s'], 'reason': 'DUPLICATE_HAND_BOX',
                     'box': h['box']} for h in nested]
        detections = [{**d, 'mask_array': rle_decode(d['mask']),
                       'appearance': None if d['appearance'] is None else np.array(d['appearance'], np.float32)}
                      for d in record['detections']]
        states = stream['tracker'].update(record['t_s'], [{'class_id': d['class_id'], 'score': d['score'],
                                                           'box': d['box'], 'mask': d['mask_array'],
                                                           'appearance': d['appearance']} for d in detections])
        ids = stream['hands'].update(record['t_s'], [h['box'] for h in kept])
        hands = [{'hand_id': hand_id, 'points': [k[:2] for k in h['keypoints']], 'valid': h['valid']}
                 for hand_id, h in zip(ids, kept)]
        objects = []
        for s in states:
            best = None
            if s['visible']:
                best = max(range(len(detections)), key=lambda k: box_iou(detections[k]['box'], s['box']),
                           default=None)
                if best is not None and box_iou(detections[best]['box'], s['box']) <= 0.9:
                    best = None
            obj = {'track_id': s['track_id'], 'class_id': s['class_id'], 'box': s['box'], 'visible': s['visible'],
                   'conflicted': s['conflicted'], 'identity': s['identity'], 'anchor_px': s['anchor_px'],
                   'confirmed': s['confirmed'], 'det_index': best,
                   'score': None if best is None else detections[best]['score'],
                   'mask': None if best is None else detections[best]['mask']}
            if best is not None:
                mask = detections[best]['mask_array']
                obj['distance_map'] = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
            objects.append(obj)
        confirmed = [o for o in objects if o['confirmed']]
        association = []
        for hand in hands:
            geometry = hand_geometry(hand, 5)
            if geometry is None:
                association.append({'hand_id': hand['hand_id'], 'status': 'TOO_FEW_POINTS'})
                continue
            for o in confirmed:
                if o['visible']:
                    association.append({'hand_id': hand['hand_id'], 'track_id': o['track_id'],
                                        'box_distance': round(hand_object_distance(geometry, o, 'box'), 3),
                                        'mask_distance': round(hand_object_distance(geometry, o, 'mask'), 3)})
        frame = {'session': record['session'], 'generation': record['generation'], 'frame_id': record['frame_id'],
                 't_s': record['t_s'], 'hands': hands, 'objects': confirmed, 'commands': record.get('commands', [])}
        for name, machine in self.machines.items():
            new, bad = machine.step(frame)
            events += [{**e, 'geometry': name} for e in new]
            rejects += [{**r, 'geometry': name} for r in bad]
        output = {'session': record['session'], 'generation': record['generation'], 'frame_id': record['frame_id'],
                  't_s': record['t_s'], 't_ns': record['t_ns'], 'size': record['size'], 'hand_ids': ids,
                  'hands': [{'hand_id': i, **h} for i, h in zip(ids, kept)],
                  'association': association,
                  'tracks': [{k: v for k, v in o.items() if k != 'distance_map'} for o in objects]}
        return output, events, rejects


def draw(image, record, fused, recent):
    canvas = image.copy()
    for d in record['detections']:
        mask = rle_decode(d['mask'])
        canvas[mask] = (0.6 * canvas[mask] + 0.4 * np.array([0, 160, 255])).astype(np.uint8)
    for t in (fused or {}).get('tracks', []):
        x1, y1, x2, y2 = (int(v) for v in t['box'])
        color = (0, 255, 0) if t['visible'] else (128, 128, 128)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
        label = f"{NAMES.get(t['class_id'], t['class_id'])} #{t['track_id']}" + \
            (' ?' if t['identity'] == 'unknown' else '') + ('' if t['visible'] else ' (hidden)')
        cv2.putText(canvas, label, (x1, max(12, y1 - 3)), 0, 0.45, color, 1)
    for h in (fused or {}).get('hands', []):
        for (x, y, _), ok in zip(h['keypoints'], h['valid']):
            cv2.circle(canvas, (int(x), int(y)), 2, (0, 0, 255) if ok else (0, 255, 255), -1)
        cv2.putText(canvas, h['hand_id'], (int(h['box'][0]), int(h['box'][3]) + 12), 0, 0.45, (0, 0, 255), 1)
    cv2.putText(canvas, f"s={record['session']} g={record['generation']} f={record['frame_id']} "
                f"t={record['t_s']:.2f}", (6, 14), 0, 0.45, (255, 255, 255), 1)
    for k, text in enumerate(recent[-4:]):
        cv2.putText(canvas, text, (6, canvas.shape[0] - 8 - 16 * k), 0, 0.45, (255, 255, 0), 1)
    return canvas


def process(samples, out, perception_labels, timings, hand_dedup, fps=None):
    """Consume (record, image) pairs in order. Only scalar timings grow with clip length."""
    fusion = Fusion(hand_dedup)
    out.mkdir(parents=True, exist_ok=False)  # never write into an earlier run
    writer, recent, counts = None, [], {'frames_in': 0, 'accepted': 0, 'events': {}, 'rejects': {},
                                        'hand_frames': 0, 'hand_frames_5_valid': 0, 'object_frames': 0}
    fusion_ms = []
    with ExitStack() as resources:
        files = {name: resources.enter_context((out / f'{name}.jsonl').open('x'))
                 for name in ('frames', 'tracks', 'events', 'rejects')}
        for record, image in samples:
            counts['frames_in'] += 1
            start = time.perf_counter()
            fused, events, rejects = fusion.step(record)
            fusion_ms.append((time.perf_counter() - start) * 1000)
            files['frames'].write(json.dumps(record) + '\n')
            for r in rejects:
                counts['rejects'][r['reason']] = counts['rejects'].get(r['reason'], 0) + 1
                files['rejects'].write(json.dumps(r) + '\n')
            if fused is not None:
                counts['accepted'] += 1
                counts['hand_frames'] += bool(record['hands'])
                counts['hand_frames_5_valid'] += any(sum(h['valid']) >= 5 for h in record['hands'])
                counts['object_frames'] += bool(record['detections'])
                files['tracks'].write(json.dumps(fused) + '\n')
                for e in events:
                    key = f"{e['geometry']}:{e['kind']}" + (f"/{e['reason']}" if e['reason'] else '')
                    counts['events'][key] = counts['events'].get(key, 0) + 1
                    files['events'].write(json.dumps(e) + '\n')
                    recent.append(f"{e['geometry']} {e['kind']} {e['reason'] or ''} #{e['track_id']} @{e['t_s']:.2f}")
                    recent = recent[-4:]
            # Keep one overlay frame per input, even if fusion rejects a record.
            if image is not None:
                canvas = draw(image, record, fused, recent)
                if writer is None:
                    size = (canvas.shape[1], canvas.shape[0])
                    writer = cv2.VideoWriter(str(out / 'overlay.partial.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                             fps, size)
                    resources.callback(writer.release)
                    if not writer.isOpened():
                        raise RuntimeError('OVERLAY_OPEN_FAILED')
                if canvas.shape[:2] != size[::-1]:
                    raise RuntimeError('FRAME_SIZE_CHANGED')
                if writer.write(canvas) is False or not writer.isOpened():
                    raise RuntimeError('OVERLAY_WRITE_FAILED')

    def stats(values):
        return {'p50': round(float(np.median(values)), 2), 'p95': round(float(np.quantile(values, .95)), 2)} \
            if values else 'NA'
    return {**counts, 'perception': perception_labels,
            'latency_ms': {**{k: stats([t[k] for t in timings]) for k in (timings[0] if timings else {})},
                           'fusion': stats(fusion_ms)},
            'note': 'events are pipeline behaviour; no real action ground truth, no accuracy claim'}


def publish(out, summary):
    save(out / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


def checked_frames(capture, count):
    """OpenCV reports both EOF and decode failure as False. Require the declared frame count."""
    for n in range(count):
        ok, frame = capture.read()
        if not ok or frame is None or not frame.size:
            raise RuntimeError(f'VIDEO_READ_FAILED frame={n + 1} expected={count}')
        yield frame
    if capture.read()[0]:
        raise RuntimeError(f'VIDEO_FRAME_COUNT_MISMATCH expected={count}')


def read_images(paths):
    for path in paths:
        image = cv2.imread(str(path))
        if image is None or not image.size:
            raise RuntimeError(f'IMAGE_READ_FAILED {path}')
        yield image


@contextmanager
def read_inputs(args):
    with ExitStack() as resources:
        fps = args.fps
        if args.images:
            paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in ('.jpg', '.png'))
            frames = read_images(paths)
        else:
            capture = cv2.VideoCapture(str(args.video))
            resources.callback(capture.release)
            if not capture.isOpened():
                raise RuntimeError(f'VIDEO_OPEN_FAILED {args.video}')
            reported = capture.get(cv2.CAP_PROP_FPS)
            if math.isfinite(reported) and reported > 0:
                fps = reported
            count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            if not math.isfinite(count) or count < 1:
                raise RuntimeError('VIDEO_FRAME_COUNT_UNAVAILABLE')
            frames = checked_frames(capture, round(count))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError('INVALID_FPS')
        yield frames, fps


def verify_overlay(out, fps, count, size):
    # VideoWriter.write normally returns None even when the backend drops frames.
    path = out / 'overlay.partial.mp4'
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise RuntimeError('OVERLAY_REOPEN_FAILED')
        actual_fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isclose(actual_fps, fps, abs_tol=0.001):
            raise RuntimeError(f'OVERLAY_FPS_MISMATCH expected={fps} got={actual_fps}')
        for image in checked_frames(capture, count):
            if image.shape[:2] != size:
                raise RuntimeError('OVERLAY_SIZE_MISMATCH')
    finally:
        capture.release()
    path.rename(out / 'overlay.mp4')
    return {'input_fps': fps, 'overlay_fps': actual_fps, 'overlay_frames': count}


def run(args):
    with read_inputs(args) as (images, fps):
        warmup = list(islice(images, 3))
        if not warmup:
            raise SystemExit('NO_FRAMES')
        perception = Perception(args)
        for image in warmup:
            perception(image)
        timings = []

        def samples():
            for n, image in enumerate(chain(warmup, images)):
                hands, detections, ms = perception(image)
                ms['perception_total'] = sum(ms.values())
                timings.append(ms)
                record = {'session': args.session, 'generation': args.generation, 'frame_id': n + 1,
                          't_s': round(n / fps, 6), 't_ns': int(round(n / fps * 1e9)),
                          'completed_mono_ns': time.monotonic_ns(),
                          'size': [image.shape[1], image.shape[0]], 'hands': hands, 'detections': detections}
                yield record, image

        summary = process(samples(), args.out, perception.labels, timings, args.hand_dedup, fps)
    summary.update(verify_overlay(args.out, fps, summary['frames_in'], warmup[0].shape[:2]))
    publish(args.out, summary)


FAULTS = ('stream', 'hand-points', 'object-short', 'object-long', 'cancel', 'second-hand')


def inject_fault(records, name, at_s):
    """One labelled fault applied to real perception outputs, starting at at_s. Returns (records, description)."""
    r = [json.loads(json.dumps(x)) for x in records]
    start = next(k for k, x in enumerate(r) if x['t_s'] >= at_s)

    def window(seconds):
        return [x for x in r[start:] if x['t_s'] < r[start]['t_s'] + seconds]
    if name == 'stream':
        old = json.loads(json.dumps(r[start - 1]))
        for x in r[start:]:
            x['generation'] += 1
        r[start + 3:start + 3] = [old]                                      # old generation arrives late
        r[start + 6:start + 6] = [json.loads(json.dumps(r[start + 5]))]     # duplicate
        r[start + 9:start + 9] = [dict(r[start + 8], t_s=-1.0, frame_id=r[start + 8]['frame_id'] + 1000)]
        new_session = [dict(json.loads(json.dumps(x)), session=x['session'] + '-next', generation=1,
                            frame_id=k + 1, t_s=k / 30, t_ns=int(k / 30 * 1e9)) for k, x in enumerate(records[:10])]
        r += new_session + [json.loads(json.dumps(records[-1]))]            # old session after new one
        text = 'generation bump, late old-generation frame, duplicate, negative timestamp, new session, late old one'
    elif name == 'hand-points':
        for x in window(0.5):
            for h in x['hands']:
                h['valid'] = [False] * len(h['valid'])
        text = 'all hand points invalid for 0.5 s'
    elif name in ('object-short', 'object-long'):
        seconds = 0.3 if name == 'object-short' else 1.5
        for x in window(seconds):
            x['detections'] = []
        text = f'all object detections missing for {seconds} s'
    elif name == 'cancel':
        r[start]['commands'] = ['cancel']
        text = 'operator cancel on one frame'
    elif name == 'second-hand':
        for x in r[start:]:
            for h in list(x['hands']):
                copy = json.loads(json.dumps(h))
                copy['box'] = [h['box'][0] + 60, h['box'][1], h['box'][2] + 60, h['box'][3]]
                copy['keypoints'] = [[p[0] + 60, p[1], p[2]] for p in h['keypoints']]
                copy['source'] = 'injected'
                x['hands'].append(copy)
        text = 'copy of each hand shifted 60 px appears (two hands compete for the object)'
    else:
        raise ValueError(f'UNKNOWN_FAULT {name}')
    return r, f'{text}; starts at t={at_s} s'


def replay(args):
    records = [json.loads(line) for line in args.cache.read_text().splitlines()]
    labels = {'source': f'cache {args.cache}', 'sha256': sha(args.cache)}
    if args.fault:
        records, labels['fault'] = inject_fault(records, args.fault, args.fault_at)
    summary = process(((r, None) for r in records), args.out, labels, [], args.hand_dedup)
    publish(args.out, summary)


# ---------- semi-synthetic composition ----------
def hand_cutout(annotation, person, image):
    """Person mask limited to the dilated hull of the 21 annotated hand points (no torso)."""
    mask = np.zeros(image.shape[:2], np.uint8)
    for polygon in person['segmentation']:
        cv2.fillPoly(mask, [np.array(polygon, np.int32).reshape(-1, 2)], 1)
    x, y, w, h = annotation['box']
    visible = annotation['points'][annotation['points'][:, 2] > 0, :2].astype(np.int32)
    hull = np.zeros_like(mask)
    cv2.fillConvexPoly(hull, cv2.convexHull(visible), 1)
    radius = max(3, int(0.12 * max(w, h)))
    hull = cv2.dilate(hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2))
    mask &= hull
    ys, xs = np.nonzero(mask)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    return image[y0:y1, x0:x1].copy(), mask[y0:y1, x0:x1].astype(bool), np.array([x0, y0])


def compose(args):
    from j03_pose import Runner, hand_detect, hand_keypoints
    from j04_tracking import Assets, place
    args.out.mkdir(parents=True, exist_ok=False)
    assets = Assets()
    wholebody = json.loads(args.wholebody.read_text())
    engines = args.assets / 'engines'
    det = Runner(args.assets / 'rtmdet_nano/end2end.onnx', 'ort-cpu', engines)
    kpt = Runner(args.assets / 'rtmpose_hand/end2end.onnx', 'trt-fp16', engines)
    candidates = []
    for a in wholebody['annotations']:
        if a['image_id'] not in assets.images or a.get('iscrowd') or not isinstance(a.get('segmentation'), list):
            continue
        for side in ('left', 'right'):
            points = np.array(a[f'{side}hand_kpts'], float).reshape(21, 3)
            box = a[f'{side}hand_box']
            if a.get(f'{side}hand_valid') and max(box[2], box[3]) >= 90 and (points[:, 2] > 0).sum() >= 19:
                candidates.append({'image_id': a['image_id'], 'annotation_id': a['id'], 'box': box,
                                   'points': points, 'person': a})
    background = assets.background(assets.backgrounds[args.background])
    cup = assets.pools['cup'][args.cup]
    other = assets.pools['cup'][args.cup + 1]
    cup_patch, cup_alpha = assets.cutout(cup, 100)
    other_patch, other_alpha = assets.cutout(other, 100)
    chosen = None
    for candidate in candidates[:args.search]:
        image = assets.read(candidate['image_id'])
        patch, alpha, origin = hand_cutout(candidate, candidate['person'], image)
        scale = 100 / max(candidate['box'][2], candidate['box'][3])
        patch = cv2.resize(patch, None, fx=scale, fy=scale)
        alpha = cv2.resize(alpha.astype(np.uint8), (patch.shape[1], patch.shape[0]),
                           interpolation=cv2.INTER_NEAREST).astype(bool)
        points = (candidate['points'][:, :2] - origin) * scale
        tips = points[[4, 8, 12, 16, 20]].mean(0)
        canvas = background.copy()
        place(canvas, patch, alpha, 320 - tips[0] + patch.shape[1] / 2, 200 - tips[1] + patch.shape[0])
        found = hand_detect(det, canvas)
        if found:
            _, scores = hand_keypoints(kpt, canvas, Roi.from_box(found[0]['box'], 256, 256))
            if (scores >= 0.3).sum() >= 10:
                chosen = (candidate, patch, alpha, points, tips)
                break
    if chosen is None:
        raise SystemExit('NO_HAND_CUTOUT_DETECTED_IN_SEARCH')
    candidate, patch, alpha, points, tips = chosen

    def lerp(a, b, t, t0, t1):
        u = min(max((t - t0) / (t1 - t0), 0.0), 1.0)
        return (1 - u) * np.array(a, float) + u * np.array(b, float)
    start_cup, end_cup = np.array([230.0, 300.0]), np.array([420.0, 300.0])
    grip_offset = np.array([-30.0, -40.0])  # fingertips on the side of the cup, so it stays visible
    script = []
    frames = out_frames = args.out / 'frames'
    out_frames.mkdir()
    for n in range(int(6.0 * 30)):
        t = n / 30
        cup_at = lerp(start_cup, end_cup, t, 2.0, 3.2)
        grip = cup_at + grip_offset
        away = np.array([60.0, 420.0])
        if t < 1.0:
            tip_at, phase = lerp(away, grip, t, 0.0, 1.0), 'approach'
        elif t < 2.0:
            tip_at, phase = grip, 'grasp'
        elif t < 3.2:
            tip_at, phase = grip, 'move'
        elif t < 4.4:
            tip_at, phase = grip, 'rest'
        else:
            tip_at, phase = lerp(grip, np.array([620.0, 440.0]), t, 4.4, 5.4), 'withdraw'
        canvas = background.copy()
        place(canvas, cup_patch, cup_alpha, *cup_at)
        place(canvas, other_patch, other_alpha, 560.0, 260.0)
        corner = tip_at - tips
        place(canvas, patch, alpha, corner[0] + patch.shape[1] / 2, corner[1] + patch.shape[0])
        cv2.imwrite(str(frames / f'{n:04d}.png'), canvas)
        script.append({'n': n, 't_s': t, 'phase': phase, 'cup_bottom_center': cup_at.tolist(),
                       'fingertips': tip_at.tolist()})
    save(args.out / 'script.json', {'kind': 'semi-synthetic composite; script is fixture truth, not real action',
                                    'hand_image_id': candidate['image_id'], 'hand_annotation_id':
                                    candidate['annotation_id'], 'cup_annotation_id': cup['id'],
                                    'other_cup_annotation_id': other['id'], 'frames': script})
    print(f"composed {len(script)} frames with hand from image {candidate['image_id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='step', required=True)
    p = sub.add_parser('compose')
    p.add_argument('--assets', type=pathlib.Path, required=True)
    p.add_argument('--wholebody', type=pathlib.Path, required=True)
    p.add_argument('--out', type=pathlib.Path, required=True)
    p.add_argument('--background', type=int, default=0)
    p.add_argument('--cup', type=int, default=0)
    p.add_argument('--search', type=int, default=60)
    p = sub.add_parser('run')
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--images', type=pathlib.Path)
    group.add_argument('--video', type=pathlib.Path)
    p.add_argument('--assets', type=pathlib.Path, required=True)
    p.add_argument('--seg-engine', type=pathlib.Path, required=True)
    p.add_argument('--out', type=pathlib.Path, required=True)
    p.add_argument('--fps', type=float, default=30)
    p.add_argument('--session', default='offline')
    p.add_argument('--generation', type=int, default=1)
    p.add_argument('--keypoint-threshold', type=float, default=0.3)
    p.add_argument('--det-engine', type=pathlib.Path, help='TensorRT pre-NMS hand detector (default ORT CPU)')
    p.add_argument('--det-threshold', type=float, default=0.3)
    p.add_argument('--hand-padding', type=float, default=1.25)
    p.add_argument('--wrist-pose', type=pathlib.Path, help='YOLOv8n-Pose ONNX for extra wrist-based hand boxes')
    p = sub.add_parser('replay')
    p.add_argument('--cache', type=pathlib.Path, required=True)
    p.add_argument('--out', type=pathlib.Path, required=True)
    p.add_argument('--fault', choices=FAULTS)
    p.add_argument('--fault-at', type=float, default=1.5)
    for command in ('run', 'replay'):
        sub.choices[command].add_argument('--hand-dedup', type=float, default=0.7,
                                          help='drop nested hand boxes (intersection/smaller area); 0 disables')
    args = parser.parse_args()
    {'compose': compose, 'run': run, 'replay': replay}[args.step](args)


if __name__ == '__main__':
    main()
