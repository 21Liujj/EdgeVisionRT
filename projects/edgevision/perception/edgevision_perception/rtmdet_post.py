"""RTMDet-Ins post-processing variants; every optimisation is an independent switch.

E0 (all defaults) calls the original rtmdet_ins functions unchanged. CPU variants
keep the same thresholds, NMS rule and max detections; only the implementation
changes. The GPU path keeps TensorRT outputs on the device and copies back only
boxes and final masks, running on the engine's stream so ordering is implicit.
"""
import contextlib
import dataclasses
import time

import numpy as np
import torch
from torch.nn import functional as F

from edgevision_perception import rtmdet_ins as ins

SCORE_THR, IOU_THR, NMS_PRE, MAX_DET, MASK_SCORE = 0.05, 0.6, 1000, 100, 0.3


@dataclasses.dataclass(frozen=True)
class PostConfig:
    nms: str = 'loop'            # loop (E0) | area_once | torchvision
    grid: str = 'rebuild'        # rebuild (E0) | cached
    conv: str = 'loop'           # loop (E0) | grouped
    interp: str = 'per_instance'  # per_instance (E0) | batched

    def __post_init__(self):
        allowed = {'nms': ('loop', 'area_once', 'torchvision'), 'grid': ('rebuild', 'cached'),
                   'conv': ('loop', 'grouped'), 'interp': ('per_instance', 'batched')}
        for key, values in allowed.items():
            if getattr(self, key) not in values:
                raise ValueError(f'UNKNOWN_{key.upper()} {getattr(self, key)}')


class Timer:
    """Accumulating CPU wall-clock stage timer (milliseconds)."""

    def __init__(self):
        self.ms = {}

    @contextlib.contextmanager
    def __call__(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.ms[name] = self.ms.get(name, 0.0) + (time.perf_counter() - start) * 1000


def nms_area_once(boxes, scores, classes, iou_thr):
    """Same greedy rule as ins._nms, areas computed once."""
    order = np.argsort(-scores, kind='stable')
    shifted = boxes + classes[:, None] * 4096.0
    x1, y1, x2, y2 = shifted.T
    area = (x2 - x1) * (y2 - y1)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        w = np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest])
        h = np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest])
        inter = np.maximum(w, 0) * np.maximum(h, 0)
        order = rest[inter / (area[i] + area[rest] - inter + 1e-9) <= iou_thr]
    return np.array(keep, int)


def nms_torchvision(boxes, scores, classes, iou_thr):
    from torchvision.ops import batched_nms
    keep = batched_nms(torch.from_numpy(boxes.astype(np.float32)), torch.from_numpy(scores.astype(np.float32)),
                       torch.from_numpy(classes.astype(np.int64)), iou_thr)
    return keep.numpy()


_NMS = {'loop': ins._nms, 'area_once': nms_area_once, 'torchvision': nms_torchvision}
_GRID = {}


def grid_for(h, w, device):
    key = (h, w, str(device))
    if key not in _GRID:
        ys, xs = torch.meshgrid(torch.arange(h, device=device) * 8, torch.arange(w, device=device) * 8,
                                indexing='ij')
        _GRID[key] = torch.stack([xs, ys]).float()
    return _GRID[key]


def split_params(kernels):
    """(N,169) -> grouped-conv weights and biases for N instances."""
    n = kernels.shape[0]
    w1, w2, w3, b1, b2, b3 = torch.split(kernels, [80, 64, 8, 8, 8, 1], 1)
    return (w1.reshape(n * 8, 10, 1, 1), w2.reshape(n * 8, 8, 1, 1), w3.reshape(n, 8, 1, 1),
            b1.reshape(n * 8), b2.reshape(n * 8), b3.reshape(n))


def grouped_logits(feat, grid, priors, kernels):
    """feat (8,H,W), priors (N,3: x,y,stride) -> (N,1,H,W) mask logits, one grouped conv stack."""
    n, (h, w) = priors.shape[0], feat.shape[-2:]
    relative = (priors[:, :2, None, None] - grid[None]) / (priors[:, 2, None, None, None] * 8)
    x = torch.cat([relative, feat[None].expand(n, -1, -1, -1)], 1).reshape(1, n * 10, h, w)
    w1, w2, w3, b1, b2, b3 = split_params(kernels)
    x = F.relu(F.conv2d(x, w1, b1, groups=n))
    x = F.relu(F.conv2d(x, w2, b2, groups=n))
    return F.conv2d(x, w3, b3, groups=n).reshape(n, 1, h, w)


def resize_batch(logits, meta):
    """(N,1,h,w) logits -> (N,H,W) boolean masks at source size (same ops as E0, batched)."""
    x = F.interpolate(logits, scale_factor=8, mode='bilinear', align_corners=False)
    x = x[:, :, :meta['new_h'], :meta['new_w']].sigmoid()
    x = F.interpolate(x, size=(meta['height'], meta['width']), mode='bilinear', align_corners=False)
    return x[:, 0] > 0.5


def decode_cpu(outputs, meta, config, timer, mask_score=MASK_SCORE, chunk=32):
    """CPU post-processing from numpy outputs. Returns detections with source boxes and masks."""
    import cv2
    dets = ins.decode_boxes(outputs, SCORE_THR, IOU_THR, NMS_PRE, MAX_DET, nms=_NMS[config.nms], timer=timer)
    shown = [d for d in dets if d['score'] >= mask_score]
    if config == PostConfig(nms=config.nms, grid=config.grid):  # conv/interp unchanged: the original E0 loop
        cached = grid_for(*outputs['mask_feat'].shape[-2:], 'cpu') if config.grid == 'cached' else None
        masks = ins.decode_masks(outputs['mask_feat'], shown, meta, timer=timer, grid=cached)
    else:
        masks = []
        if shown:
            with timer('mask_grid'):
                feat = torch.from_numpy(np.asarray(outputs['mask_feat'], np.float32))[0]
                h, w = feat.shape[-2:]
                if config.grid == 'cached':
                    grid = grid_for(h, w, 'cpu')
                else:
                    ys, xs = torch.meshgrid(torch.arange(h) * 8, torch.arange(w) * 8, indexing='ij')
                    grid = torch.stack([xs, ys]).float()
            priors = torch.from_numpy(np.stack([d['prior'] for d in shown]).astype(np.float32))
            kernels = torch.from_numpy(np.stack([d['kernel'] for d in shown]).astype(np.float32))
            logits = []
            with timer('mask_conv'):
                if config.conv == 'grouped':
                    for s in range(0, len(shown), chunk):
                        logits.append(grouped_logits(feat, grid, priors[s:s + chunk], kernels[s:s + chunk]))
                else:
                    for n in range(len(shown)):
                        logits.append(grouped_logits(feat, grid, priors[n:n + 1], kernels[n:n + 1]))
                logits = torch.cat(logits)
            if config.interp == 'batched':
                with timer('interpolate'):
                    for s in range(0, len(shown), chunk):
                        masks += list(resize_batch(logits[s:s + chunk], meta).numpy())
            else:
                for n in range(len(shown)):
                    with timer('interpolate'):
                        x = F.interpolate(logits[n:n + 1], scale_factor=8, mode='bilinear', align_corners=False)
                        probability = x[0, 0, :meta['new_h'], :meta['new_w']].sigmoid().numpy()
                    with timer('inverse_map'):
                        full = cv2.resize(probability, (meta['width'], meta['height']),
                                          interpolation=cv2.INTER_LINEAR)
                        masks.append(full > 0.5)
    for det, mask in zip(shown, masks):
        det['mask'] = mask
    with timer('box_inverse'):
        for det in dets:
            det['box'] = ins.to_source_box(det['box'], meta)
    return dets


class GpuPost:
    """All post-processing on the device; events measure GPU completion, not submission."""

    def __init__(self, stream, chunk=32):
        self.stream, self.chunk = stream, chunk
        self.events = []

    def _mark(self, name):
        event = torch.cuda.Event(enable_timing=True)
        event.record(self.stream)
        self.events.append((name, event))

    def gpu_ms(self):
        return {name: self.events[i - 1][1].elapsed_time(event) for i, (name, event) in enumerate(self.events) if i}

    def __call__(self, outputs, meta, timer, mask_score=MASK_SCORE):
        from torchvision.ops import batched_nms
        self.events = []
        with torch.cuda.stream(self.stream), torch.no_grad():
            self._mark('start')
            with timer('submit_boxes_nms'):
                boxes, scores, classes, kernels, priors = [], [], [], [], []
                for stride in ins.STRIDES:
                    cls = outputs[f'cls{stride}'][0].float().sigmoid()
                    _, h, w = cls.shape
                    flat = cls.reshape(80, -1).T
                    cells, labels = (flat > SCORE_THR).nonzero(as_tuple=True)  # waits for the engine
                    if not cells.numel():
                        continue
                    value = flat[cells, labels]
                    order = torch.sort(value, descending=True, stable=True).indices[:NMS_PRE]
                    cells, labels, value = cells[order], labels[order], value[order]
                    xs, ys = (cells % w) * stride, torch.div(cells, w, rounding_mode='floor') * stride
                    dist = outputs[f'reg{stride}'][0].reshape(4, -1).T[cells].float()
                    boxes.append(torch.stack([xs - dist[:, 0], ys - dist[:, 1], xs + dist[:, 2], ys + dist[:, 3]], 1))
                    scores.append(value)
                    classes.append(labels)
                    kernels.append(outputs[f'kernel{stride}'][0].reshape(169, -1).T[cells].float())
                    priors.append(torch.stack([xs, ys, torch.full_like(xs, stride)], 1).float())
                found = bool(boxes)
                if found:
                    boxes, scores, classes, kernels, priors = (torch.cat(v) for v in
                                                               (boxes, scores, classes, kernels, priors))
                    keep = batched_nms(boxes, scores, classes, IOU_THR)[:MAX_DET]
                    boxes, scores, classes, kernels, priors = (v[keep] for v in
                                                               (boxes, scores, classes, kernels, priors))
            self._mark('boxes_nms')
            masks = None
            if found:
                shown = scores >= mask_score
                count = int(shown.sum())
                if count:
                    with timer('submit_masks'):
                        feat = outputs['mask_feat'][0].float()
                        grid = grid_for(*feat.shape[-2:], feat.device)
                        k, p = kernels[shown], priors[shown]
                        masks = torch.cat([resize_batch(grouped_logits(feat, grid, p[s:s + self.chunk],
                                                                       k[s:s + self.chunk]), meta)
                                           for s in range(0, count, self.chunk)])
            self._mark('masks')
            with timer('d2h_results'):
                host_boxes = boxes.cpu().numpy() if found else []
                host_scores = scores.cpu().numpy() if found else []
                host_classes = classes.cpu().numpy() if found else []
                host_masks = masks.cpu().numpy() if masks is not None else []
            self._mark('d2h')
        self.stream.synchronize()
        with timer('box_inverse'):
            dets, used = [], 0
            for n in range(len(host_boxes)):
                det = {'box': ins.to_source_box(host_boxes[n], meta), 'score': float(host_scores[n]),
                       'class_id': int(host_classes[n])}
                if det['score'] >= mask_score:
                    det['mask'] = host_masks[used]
                    used += 1
                dets.append(det)
        return dets
