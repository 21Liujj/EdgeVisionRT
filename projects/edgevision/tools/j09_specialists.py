"""On-demand single-thread Jetson specialists for a caller-owned BGR frame.

    with Specialist(dict(pose=pose_engine, det=hand_pre_nms_engine,
                         kpt=simcc_engine, segment=instance_engine, wrist=True)) as s:
        people = s.step('pose', bgr, frame_id)
        hands = s.step('hand', bgr, frame_id)     # shares the same pose inference
        instances = s.step('segment', bgr, frame_id)

Supply only the engines needed. Reset between clips/generations. First-call time
includes lazy loading. No image capture, asset search, engine build or download.
"""
import hashlib
import json
from pathlib import Path
import threading
import time


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(kind, path):
    """Use already-built static J03/J04 engines. Runner(onnx, ...) may build, so avoid it."""
    if kind == 'segment':
        from j04_optimize import Pipeline
        model = Pipeline(path, 'gpu-pre')
        engine = model.engine
        expected = {'mask_feat'} | {f'{head}{s}' for head in ('cls', 'reg', 'kernel') for s in (8, 16, 32)}
    elif kind == 'det':
        from j03_detector_trt import BOXES, SCORES, SubgraphDetector
        model = SubgraphDetector(path)
        engine, expected = model.engine, {BOXES, SCORES}
    else:
        # j03_pose adds the sibling perception package to the module search path.
        import j03_pose
        from edgevision_perception.trt_runner import Engine
        engine = Engine(path)
        expected = {'output0'} if kind == 'pose' else {'simcc_x', 'simcc_y'}
        model = None
    from edgevision_perception.trt_runner import trt
    inputs = [n for n in engine.names if n not in engine.outputs]
    check(len(inputs) == 1 and expected.issubset(engine.outputs), 'ENGINE_BINDINGS_'+kind)
    name = inputs[0]
    size = {'pose': 640, 'det': 320, 'kpt': 256, 'segment': 640}[kind]
    check(tuple(engine.engine.get_tensor_shape(name)) == (1, 3, size, size)
          and engine.engine.get_tensor_dtype(name) == trt.DataType.FLOAT, 'ENGINE_INPUT_'+kind)
    if model is not None:
        check(name == 'input', 'ENGINE_INPUT_NAME_'+kind)
    elif kind == 'pose':
        check(tuple(engine.outputs['output0'].shape) == (1, 56, 8400), 'POSE_OUTPUT')
    else:
        check(all(tuple(engine.outputs[k].shape) == (1, 21, 512) for k in expected), 'HAND_OUTPUT')
    return (model if model is not None else lambda x: engine({name: x})), engine.stream


class Specialist:
    """One owner, one current-frame cache. Results contain source-pixel geometry only."""

    def __init__(self, config):
        check(isinstance(config, dict) and not config.keys()-{'pose', 'det', 'kpt', 'segment', 'wrist'},
              'SPECIALIST_CONFIG')
        self.wrist = config.get('wrist', False)
        check(type(self.wrist) is bool and (not self.wrist or 'pose' in config), 'WRIST_NEEDS_POSE')
        check('kpt' not in config or 'det' in config or self.wrist, 'HAND_NEEDS_PROPOSALS')
        self.paths = {}
        for kind, value in config.items():
            if kind != 'wrist':
                check(isinstance(value, (str, Path)), 'ENGINE_PATH_'+kind)
                path = Path(value).expanduser().resolve(strict=True)
                check(path.is_file() and path.stat().st_size > 0, 'ENGINE_FILE_'+kind)
                self.paths[kind] = path
        self.owner = threading.current_thread()
        self.closed = False
        self.models = {}
        self.reset()

    def _owner(self):
        if threading.current_thread() is not self.owner:
            raise RuntimeError('SPECIALIST_THREAD')
        if self.closed:
            raise RuntimeError('SPECIALIST_CLOSED')

    def reset(self):
        self._owner()
        self.last, self.signature, self.cache = -1, None, {}

    def close(self):
        if self.closed:
            return
        self._owner()
        for _, stream in self.models.values():
            stream.synchronize()
        self.models.clear()
        self.reset()
        self.closed = True

    def __enter__(self):
        self._owner()
        return self

    def __exit__(self, *exc):
        self.close()

    def _model(self, kind):
        if kind not in self.models:
            self.models[kind] = load(kind, self.paths[kind])
        return self.models[kind][0]

    def _pose(self, bgr):
        from j03_pose import pose_preprocess, pose_decode
        tensor, geometry = pose_preprocess(bgr)
        return pose_decode(self._model('pose')(tensor)['output0'], geometry, conf=.25)

    def _hands(self, bgr):
        from j03_pose import Roi, box_iou, hand_detect, hand_keypoints
        proposals = []
        if 'det' in self.paths:
            for det in hand_detect(self._model('det'), bgr, conf=.3)[:2]:
                proposals.append(dict(box=det['box'], score=det['score'], source='detector'))
        if self.wrist:
            from j03_eval import wrist_boxes
            for box in wrist_boxes(self._items('pose', bgr)):
                if len(proposals) < 4 and all(box_iou(box, h['box']) < .3 for h in proposals):
                    proposals.append(dict(box=list(map(float, box)), score=None, source='wrist'))
        if 'kpt' in self.paths:
            for hand in proposals:
                roi = Roi.from_box(hand['box'], 256, 256, padding=1.25)
                points, scores = hand_keypoints(self._model('kpt'), bgr, roi)
                check(len(points) == len(scores) == 21, 'HAND_KEYPOINT_COUNT')
                hand['keypoints'] = [[round(float(x), 2), round(float(y), 2), round(float(s), 4)]
                                     for (x, y), s in zip(points, scores)]
                hand['valid_points'] = sum(float(s) >= .3 for s in scores)
        return proposals

    def _segment(self, bgr):
        detections, _ = self._model('segment')(bgr, mask_score=.3)
        items = []
        for d in detections:
            if d['score'] < .3:
                continue
            mask = d['mask']
            check(tuple(mask.shape) == tuple(bgr.shape[:2]), 'MASK_SHAPE')
            items.append(dict(class_id=int(d['class_id']), score=round(float(d['score']), 4),
                              box=[round(float(v), 2) for v in d['box']], mask_pixels=int(mask.sum())))
        return items

    def _items(self, task, bgr):
        if task not in self.cache:
            fn = {'pose': self._pose, 'hand': self._hands, 'segment': self._segment}[task]
            # Keep one bounded result per task, never an image, mask or mutable GPU output.
            self.cache[task] = json.dumps(fn(bgr), allow_nan=False, separators=(',', ':'))
        return json.loads(self.cache[task])

    def step(self, task, bgr, frame_id):
        self._owner()
        start = time.monotonic_ns()
        check(task in ('pose', 'hand', 'segment'), 'UNKNOWN_SPECIALIST')
        enabled = ('det' in self.paths or self.wrist) if task == 'hand' else task in self.paths
        check(enabled, 'SPECIALIST_NOT_CONFIGURED')
        check(type(frame_id) is int and frame_id >= 0 and frame_id >= self.last, 'STALE_FRAME')
        view = memoryview(bgr)
        check(view.format == 'B' and view.ndim == 3 and view.shape[2] == 3 and view.nbytes > 0, 'BGR_UINT8')
        # A caller may reuse a camera buffer. Object identity alone cannot bind a frame.
        signature = view.shape, hashlib.blake2b(view if view.c_contiguous else view.tobytes(),
                                               digest_size=16).digest()
        if frame_id != self.last:
            self.cache.clear()
            self.last, self.signature = frame_id, signature
        check(signature == self.signature, 'FRAME_CONTENT_CHANGED')
        hit = task in self.cache
        items = self._items(task, bgr)
        return dict(task=task, frame_id=frame_id, count=len(items), items=items, cache_hit=hit,
                    elapsed_us=(time.monotonic_ns()-start+999)//1000)
