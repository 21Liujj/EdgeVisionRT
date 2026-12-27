"""Sparse camera motion and residual-change proposals, not obstacle detections."""
import argparse
from collections import Counter
import json
import math
import time

import cv2 as cv
import numpy as np


def _small(bgr):
    gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
    half = cv.resize(gray, (gray.shape[1]//2, gray.shape[0]//2), interpolation=cv.INTER_AREA)
    return cv.GaussianBlur(half, (3, 3), .65)


def _mask(shape, matrix=None):
    # Exclude both the original border and pixels newly exposed by the camera.
    h, w = shape
    mask = np.zeros(shape, np.uint8)
    mask[2:-2, 2:-2] = 255
    if matrix is not None:
        valid = cv.warpAffine(mask, matrix, (w, h), flags=cv.INTER_NEAREST)
        cv.bitwise_and(mask, valid, dst=mask)
    return mask


def _regions(diff, mask):
    binary = cv.bitwise_and(cv.threshold(diff, 22, 255, cv.THRESH_BINARY)[1], mask)
    clean = cv.morphologyEx(cv.medianBlur(binary, 3), cv.MORPH_CLOSE, None)
    stats = cv.connectedComponentsWithStats(clean)[2][1:]
    # Residuals can include the vacated location of an object. Keep proposals bounded.
    stats = stats[(stats[:, 4] >= 18) & (stats[:, 2] >= 3) & (stats[:, 3] >= 3)]
    boxes = []
    for i in np.argsort(-stats[:, 4], kind='stable')[:6]:
        x, y, w, h, _ = map(int, stats[i])
        boxes.append([2*x, 2*y, 2*(x+w), 2*(y+h)])
    return boxes


def _invalid(reason, inliers=0):
    return dict(valid=False, dx=None, dy=None, rotation_deg=None, inliers=inliers,
                moving_boxes=[], reason=reason)


class Ego:
    """One instance per stream. Displacement is at image center, +right/+down, CCW degrees."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.prev = self.frame_id = None

    def step(self, bgr, frame_id):
        if (type(frame_id) is not int or frame_id < 0 or not isinstance(bgr, np.ndarray)
                or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3
                or min(bgr.shape[:2]) < 48 or any(n % 2 for n in bgr.shape[:2])):
            self.reset()
            return _invalid('frame')
        old, last = self.prev, self.frame_id
        # Only the current frame can seed the next pair, including after a cut.
        new = _small(bgr)
        self.prev, self.frame_id = new, frame_id
        if old is None:
            return _invalid('first')
        if not 1 <= frame_id-last <= 6:
            return _invalid('gap')
        if old.shape != new.shape:
            return _invalid('shape')
        h, w = new.shape
        p = cv.goodFeaturesToTrack(old, maxCorners=72, qualityLevel=.02, minDistance=6,
                                   blockSize=3, mask=_mask(old.shape))
        if p is None or len(p) < 12:
            return _invalid('texture')
        q, ok, err = cv.calcOpticalFlowPyrLK(
            old, new, p, None, winSize=(13, 13), maxLevel=1,
            criteria=(cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 12, .03))
        if q is None or ok is None or err is None:
            return _invalid('flow')
        good = ((ok[:, 0] == 1) & (err[:, 0] < 22) & np.isfinite(q[:, 0]).all(axis=1)
                & (q[:, 0] >= 2).all(axis=1) & (q[:, 0] < (w-2, h-2)).all(axis=1))
        a, b = p[good, 0], q[good, 0]
        if len(a) < 12:
            return _invalid('flow')
        mat, keep = cv.estimateAffinePartial2D(a, b, method=cv.RANSAC,
                                              ransacReprojThreshold=1.25, maxIters=64,
                                              confidence=.99, refineIters=5)
        if mat is None or keep is None or not np.isfinite(mat).all():
            return _invalid('geometry')
        support = a[keep.ravel() != 0]
        n = len(support)
        if (n < max(12, .60*len(a), .40*len(p))
                or np.any(np.ptp(support, axis=0) < (.45*w, .40*h))):
            return _invalid('support', n)
        center = np.array([(w-1)*.5, (h-1)*.5])
        dx, dy = 2*(mat[:, :2] @ center + mat[:, 2] - center)
        rotation = math.degrees(math.atan2(mat[0, 1], mat[0, 0]))
        scale = math.hypot(mat[0, 0], mat[0, 1])
        if not .95 <= scale <= 1.05 or abs(rotation) > 10 or math.hypot(dx, dy) > .4*min(w, h):
            return _invalid('jump', n)
        mask = _mask(old.shape, mat)
        diff = cv.absdiff(new, cv.warpAffine(old, mat, (w, h)))
        if cv.countNonZero(mask) < .70*w*h or cv.mean(diff, mask=mask)[0] > 18:
            return _invalid('scene', n)
        return dict(valid=True, dx=round(float(dx), 4), dy=round(float(dy), 4),
                    rotation_deg=round(rotation, 4), inliers=n,
                    moving_boxes=_regions(diff, mask), reason='ok')


def _iou(a, b):
    x, y, r, s = a
    u, v, t, z = b
    overlap = max(0, min(r, t)-max(x, u))*max(0, min(s, z)-max(y, v))
    return overlap/((r-x)*(s-y)+(t-u)*(z-v)-overlap)


def _scene(seed, height):
    rng = np.random.default_rng(seed)
    world = rng.integers(0, 256, (height+64, 384), dtype=np.uint8)
    world = cv.GaussianBlur(world, (5, 5), 1)
    for _ in range(95):
        x, y = map(int, rng.integers([0, 0], [360, height+40]))
        cv.rectangle(world, (x, y), (x+15, y+12), int(rng.integers(10, 246)), -1)
    y, x = np.indices((32, 42))
    patch = np.where((x//5 + y//4) % 2, 230, 22).astype(np.uint8)
    return world, patch


def _frame(scene, i, moving):
    world, patch = scene
    dx, dy = round(12*math.sin(.43*i)), round(7*math.cos(.39*i))
    x, y = 32-dx, 32-dy
    image = world[y:y+len(world)-64, x:x+320].copy()
    left, top = 51 + abs(i*6 % 300-150) + dx, 54 + abs(i*2 % 80-40) + dy
    if moving:
        image[top:top+32, left:left+42] = patch
    return cv.cvtColor(image, cv.COLOR_GRAY2BGR), dx, dy, [left, top, left+42, top+32]


def evaluate(frames=120, seed=41, height=180):
    """Two paired clips. All pairs count; invalid foreground pairs count as misses."""
    if frames < 2 or height not in (180, 192):
        raise ValueError('need at least two frames at 320x180 or 320x192')
    scene = _scene(seed, height)
    times, errors, reasons = [], [], Counter()
    results = {name: dict(false_positive_frames=0, foreground_hits=0)
               for name in ('compensated', 'uncompensated')}
    for moving in (False, True):
        ego = Ego()
        for i in range(frames):
            frame, x, y, box = _frame(scene, i, moving)
            start = time.perf_counter_ns()
            row = ego.step(frame, i)
            elapsed = (time.perf_counter_ns()-start)/1e6
            gray = _small(frame)
            if i:
                times.append(elapsed)
                reasons[row['reason']] += 1
                if row['valid']:
                    errors.append(math.hypot(row['dx']-(x-px), row['dy']-(y-py)))
                raw = _regions(cv.absdiff(prev, gray), _mask(gray.shape))
                for name, boxes in [('compensated', row['moving_boxes']), ('uncompensated', raw)]:
                    if moving:
                        results[name]['foreground_hits'] += int(any(_iou(b, box) >= .5 for b in boxes))
                    else:
                        results[name]['false_positive_frames'] += int(bool(boxes))
            prev, px, py = gray, x, y

    def p95(values):
        return round(sorted(values)[math.ceil(.95*len(values))-1], 4) if values else None

    return dict(source='synthetic', seed=seed, size=[320, height], pairs_per_clip=frames-1,
                valid_pairs=len(errors), reasons=dict(reasons), iou_threshold=.5,
                center_error_px_p95=p95(errors), step_ms_p95=p95(times), **results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=int, default=120, help='frames per synthetic clip')
    parser.add_argument('--seed', type=int, default=41)
    parser.add_argument('--height', type=int, choices=(180, 192), default=180)
    args = parser.parse_args()
    cv.setNumThreads(1)
    print(json.dumps(evaluate(args.frames, args.seed, args.height), allow_nan=False))
