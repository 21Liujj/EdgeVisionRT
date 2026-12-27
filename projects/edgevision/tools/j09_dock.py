"""Single-target docking marker in image pixels. No pose, range or robot commands.

Run with --out NEW.json for a deterministic synthetic 320x192 replay.
Latency includes Dock.step only, with a single OpenCV thread on the test host.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time

try:
    import cv2 as cv
    import numpy as np
except ImportError:
    cv = None


SIDE = 48  # 6 x 6 modules including one black border module on each side
ALLOWED = (7, 23)
MIN_SIDE = 24
MIN_CONTRAST = 65


def square(side):
    n = side-1
    return np.float32([[0, 0], [n, 0], [n, n], [0, n]])


def marker(dictionary, code, side):
    ar = cv.aruco
    generate = getattr(ar, 'generateImageMarker', None) or ar.drawMarker
    return generate(dictionary, code, side)


def cells(patch):
    # Ignore edges subject to resampling. Check all 16 payload and 20 border cells.
    return patch.reshape(6, 8, 6, 8)[:, 2:6, :, 2:6].mean(axis=(1, 3))


class Dock:
    def __init__(self, allowed=ALLOWED):
        if cv is None or not hasattr(cv, 'aruco'):
            raise RuntimeError('Requires NumPy and OpenCV with cv2.aruco')
        if not allowed or any(type(i) is not int or not 0 <= i < 50 for i in allowed):
            raise ValueError('Expected DICT_4X4_50 IDs')
        ar = cv.aruco
        self.dictionary = ar.getPredefinedDictionary(ar.DICT_4X4_50)
        self.white = {i: cells(marker(self.dictionary, i, SIDE)) > 127 for i in allowed}
        if hasattr(ar, 'ArucoDetector'):
            self.detect = ar.ArucoDetector(self.dictionary).detectMarkers
        else:
            self.detect = lambda gray: ar.detectMarkers(gray, self.dictionary)
        self.last_frame = -1

    def _check(self, gray, code, corners):
        h, w = gray.shape
        if (not np.isfinite(corners).all() or not cv.isContourConvex(corners)
                or (corners < 3).any() or (corners > [w-4, h-4]).any()):
            return 'BAD_GEOMETRY', None
        edges = np.linalg.norm(corners-np.roll(corners, 1, axis=0), axis=1)
        if edges.min() < MIN_SIDE:
            return 'TOO_SMALL', None
        if edges.max() > 2*edges.min() or cv.contourArea(corners) < .60*edges.min()**2:
            return 'BAD_GEOMETRY', None
        transform = cv.getPerspectiveTransform(square(SIDE), corners)
        patch = cv.warpPerspective(gray, transform, (SIDE, SIDE),
                                   flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)
        values, white = cells(patch), self.white[code]
        # Reject damaged payloads even when dictionary error correction decodes them.
        if values[white].min()-values[~white].max() < MIN_CONTRAST:
            return 'LOW_CONTRAST_OR_DAMAGE', None
        if cv.Laplacian(patch, cv.CV_32F).var() < 80:
            return 'BLURRED', None
        # Perspective projection of the square's center (diagonal intersection).
        center = np.full((1, 1, 2), (SIDE-1)/2, np.float32)
        return 'OK', cv.perspectiveTransform(center, transform)[0, 0].tolist()

    def step(self, bgr, frame_id):
        if type(frame_id) is not int or frame_id < 0:
            raise ValueError('Expected a nonnegative integer frame_id')
        result = dict(frame_id=frame_id, valid=False, ids=[], centers=[], reason='NO_MARKER')
        if frame_id <= self.last_frame:
            return dict(result, reason='STALE_FRAME')
        self.last_frame = frame_id
        if not (isinstance(bgr, np.ndarray) and bgr.dtype == np.uint8 and bgr.ndim == 3
                and bgr.shape[2] == 3 and min(bgr.shape[:2]) >= MIN_SIDE):
            return dict(result, reason='BAD_FRAME')
        gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
        # A frame dominated by pixel noise can produce thousands of candidate
        # contours. Fail closed before contour extraction on such frames.
        if cv.mean(cv.absdiff(gray[:, 1:], gray[:, :-1]))[0] > 50:
            return dict(result, reason='HIGH_NOISE')
        corners, ids, _ = self.detect(gray)
        if ids is None:
            return result
        selected = {}
        for code, raw in zip(ids.flatten().tolist(), corners):
            if code not in self.white:
                continue
            points = np.asarray(raw, np.float32).reshape(4, 2)
            if code in selected:
                if not np.allclose(points, selected[code], atol=1.5, rtol=0):
                    return dict(result, reason='DUPLICATE_ID')
                continue
            selected[code] = points
        if len(selected) != 1:
            return dict(result, reason='AMBIGUOUS' if selected else 'UNLISTED')
        code, points = next(iter(selected.items()))
        reason, center = self._check(gray, code, points)
        if center is None:
            return dict(result, reason=reason)
        return dict(result, valid=True, ids=[code], centers=[center], reason=reason)


def scenes(dictionary, cycle):
    """Only the first three cases have one admissible target."""
    rng = np.random.default_rng(9100+cycle)
    blank = np.full((192, 320), 255, np.uint8)
    code = ALLOWED[cycle % 2]
    dx, dy = rng.uniform(-10, 10, 2)

    def bgr(gray):
        return cv.cvtColor(gray, cv.COLOR_GRAY2BGR)

    def single(i, side=60):
        frame = blank.copy()
        frame[60:60+side, 45:45+side] = marker(dictionary, i, side)
        return frame

    for name, shift in [('translated', [[0, 0]]*4), ('perspective', [[7, 3], [0, 8], [-8, 1], [0, -8]]),
                        ('clutter', [[0, 5], [-3, 0], [0, -4], [3, 0]])]:
        dst = np.float32(square(60)+[48+dx, 65+dy]+np.array(shift)+rng.uniform(-.6, .6, (4, 2)))
        matrix = cv.getPerspectiveTransform(square(120), dst)
        image = cv.warpPerspective(marker(dictionary, code, 120), matrix, (320, 192), borderValue=255)
        if name == 'clutter':
            image[48:120, 200:272] = marker(dictionary, 12, 72)
            image = cv.GaussianBlur(image, (3, 3), .7)
        # Reference from the known source-to-image warp before rasterization.
        projected = matrix @ np.array([59.5, 59.5, 1.0])
        center = projected[:2]/projected[2]
        yield name, bgr(image), (code, center)

    yield 'empty', bgr(blank), None
    yield 'noise', bgr(rng.integers(0, 256, size=blank.shape, dtype=np.uint8)), None
    yield 'unlisted', bgr(single(12)), None
    yield 'small', bgr(single(7, 18)), None
    yield 'faint', bgr(100+single(7)//8), None
    yield 'blurred', bgr(cv.GaussianBlur(single(7), (25, 25), 6)), None
    for name, second in [('duplicate', 7), ('ambiguous', 23)]:
        scene = single(7)
        scene[60:120, 190:250] = marker(dictionary, second, 60)
        yield name, bgr(scene), None


def summary(values):
    if not values:
        return dict(n=0, p50=None, p95=None, maximum=None)
    ordered = sorted(values)
    n = len(ordered)
    return dict(n=n, p50=ordered[math.ceil(.5*n)-1], p95=ordered[math.ceil(.95*n)-1], maximum=ordered[-1])


def replay(cycles=10):
    if type(cycles) is not int or not 1 <= cycles <= 1000:
        raise ValueError('cycles must be 1..1000')
    dock = Dock()
    cv.setNumThreads(1)
    _, warm, _ = next(scenes(dock.dictionary, 0))
    for i in range(5):
        dock.step(warm, i)
    results, errors, times = {}, [], []
    reasons = Counter()
    for cycle in range(cycles):
        for name, image, truth in scenes(dock.dictionary, cycle):
            start = time.perf_counter_ns()
            row = dock.step(image, 5+len(times))
            times.append((time.perf_counter_ns()-start)/1e6)
            reasons[row['reason']] += 1
            case = results.setdefault(name, Counter(frames=0, correct=0, false_positive=0, misses=0))
            case['frames'] += 1
            if truth is None:
                case['false_positive'] += int(row['valid'])
                case['correct'] += int(not row['valid'])
            elif row['ids'] == [truth[0]]:
                errors.append(float(np.linalg.norm(truth[1]-row['centers'][0])))
                case['correct'] += 1
            else:
                case['misses'] += 1
    neg = len(times)-3*cycles
    false = sum(case['false_positive'] for case in results.values())
    return dict(scope='synthetic 320x192, pixel centers only, no physical docking or pose validation',
                opencv=cv.__version__, dictionary='DICT_4X4_50', allowed=list(ALLOWED),
                frames=len(times), positive_frames=3*cycles, correct_ids=len(errors), negative_frames=neg,
                false_positives=false, false_positive_rate=false/neg, center_error_px=summary(errors),
                warmup=5, step_ms=summary(times), cases=results, reasons=reasons)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--cycles', type=int, default=10)
    cli.add_argument('--out', type=Path)
    args = cli.parse_args()
    result = json.dumps(replay(args.cycles), indent=2, allow_nan=False)
    if args.out:
        with args.out.open('x', encoding='utf8') as out:
            out.write(result+'\n')
    print(result)
