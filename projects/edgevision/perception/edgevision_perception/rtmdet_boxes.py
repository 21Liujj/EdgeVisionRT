"""Shared RTMDet-Ins input and box path. No torch dependency for ORT replay."""
import numpy as np

STRIDES = (8, 16, 32)
MEAN, STD = (103.53, 116.28, 123.675), (57.375, 57.12, 58.395)  # BGR, as the mmdet config
SIZE = 640
OUTPUT_NAMES = [f'{kind}{s}' for kind in ('cls', 'reg', 'kernel') for s in STRIDES] + ['mask_feat']


def letterbox_canvas(bgr):
    """Keep-ratio resize onto a 640x640 pad-114 canvas (uint8 BGR) plus geometry."""
    import cv2
    h, w = bgr.shape[:2]
    scale = min(SIZE / w, SIZE / h)
    new_w, new_h = int(w * scale + 0.5), int(h * scale + 0.5)
    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
    canvas[:new_h, :new_w] = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    meta = {'width': w, 'height': h, 'new_w': new_w, 'new_h': new_h, 'sx': new_w / w, 'sy': new_h / h}
    return canvas, meta


def preprocess(bgr):
    canvas, meta = letterbox_canvas(bgr)
    x = (canvas.astype(np.float32) - np.float32(MEAN)) / np.float32(STD)
    return x.transpose(2, 0, 1)[None].astype(np.float32), meta


class _NoTimer:
    def __call__(self, name):
        import contextlib
        return contextlib.nullcontext()


def _nms(boxes, scores, classes, iou_thr):
    order = np.argsort(-scores, kind='stable')
    keep = []
    offset = classes[:, None] * 4096.0
    shifted = boxes + offset
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        lt = np.maximum(shifted[i, :2], shifted[rest, :2])
        rb = np.minimum(shifted[i, 2:], shifted[rest, 2:])
        inter = np.clip(rb - lt, 0, None).prod(1)
        area = (shifted[:, 2] - shifted[:, 0]) * (shifted[:, 3] - shifted[:, 1])
        order = rest[inter / (area[i] + area[rest] - inter + 1e-9) <= iou_thr]
    return np.array(keep, int)


def decode_boxes(outputs, score_thr=0.05, iou_thr=0.6, nms_pre=1000, max_det=100, nms=_nms, timer=None):
    """outputs: dict name->array. Returns input-space boxes with kernels and priors."""
    timer = timer or _NoTimer()
    boxes, scores, classes, kernels, priors = [], [], [], [], []
    with timer('score_box_decode'):
        for stride in STRIDES:
            cls = 1 / (1 + np.exp(-outputs[f'cls{stride}'][0].astype(np.float32)))  # 80xHxW
            _, h, w = cls.shape
            flat = cls.reshape(80, -1).T
            cells, labels = np.nonzero(flat > score_thr)
            if not len(cells):
                continue
            value = flat[cells, labels]
            order = np.argsort(-value, kind='stable')[:nms_pre]
            cells, labels, value = cells[order], labels[order], value[order]
            xs, ys = (cells % w) * stride, (cells // w) * stride
            dist = outputs[f'reg{stride}'][0].reshape(4, -1).T[cells]
            boxes.append(np.stack([xs - dist[:, 0], ys - dist[:, 1], xs + dist[:, 2], ys + dist[:, 3]], 1))
            scores.append(value)
            classes.append(labels)
            kernels.append(outputs[f'kernel{stride}'][0].reshape(169, -1).T[cells])
            priors.append(np.stack([xs, ys, np.full(len(xs), stride)], 1))
    if not boxes:
        return []
    with timer('nms'):
        boxes, scores, classes, kernels, priors = (np.concatenate(v) for v in (boxes, scores, classes, kernels, priors))
        keep = nms(boxes, scores, classes, iou_thr)[:max_det]
    return [{'box': boxes[i], 'score': float(scores[i]), 'class_id': int(classes[i]), 'kernel': kernels[i],
             'prior': priors[i]} for i in keep]


def to_source_box(box, meta):
    out = box / np.array([meta['sx'], meta['sy'], meta['sx'], meta['sy']])
    return np.clip(out, 0, [meta['width'], meta['height'], meta['width'], meta['height']])
