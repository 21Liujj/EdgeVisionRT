"""Re-check the four marked A4 points on a saved, empty-table frame.

Never refits the mapping. A rejection can also mean occlusion or poor lighting.
Matching image size alone does not guarantee matching camera settings.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from j02_calibrate import load_calibration, read_points, verify, sha


def detect(gray, u, v):
    """A single dark compact mark surrounded by paper in a 25 px patch."""
    x, y = round(u), round(v)
    if x < 12 or y < 12:
        return None
    patch = gray[y-12:y+13, x-12:x+13]
    if patch.shape != (25, 25) or np.median(patch) < 100:
        return None
    dark = (patch < np.median(patch) - 65).astype(np.uint8)
    _, _, stats, centers = cv2.connectedComponentsWithStats(dark, connectivity=8)
    candidates = []
    for (left, top, w, h, area), (cx, cy) in zip(stats[1:], centers[1:]):
        if (5 <= area <= 110 and 0.4 <= w / h <= 2.5 and left > 0 and top > 0
                and left + w < 25 and top + h < 25 and area >= 0.4 * w * h):
            candidates.append((x - 12 + cx, y - 12 + cy))
    return candidates[0] if len(candidates) == 1 else None


def check(gray, calibration, desk, expected, max_mm=5.0):
    def reject(reason):
        return dict(status='INVALIDATE', reason=reason)

    if gray is None or gray.ndim != 2 or gray.shape[::-1] != tuple(calibration['size']):
        return reject('IMAGE_SIZE_MISMATCH')
    if desk['calibration_sha256'] != calibration['sha256'] or desk['mode'] != calibration['mode']:
        return reject('CALIBRATION_MISMATCH')
    if not math.isfinite(max_mm) or max_mm <= 0:
        return reject('INVALID_LIMIT')
    if np.percentile(gray, 95) < 45:
        return reject('LOW_LIGHT')
    if (len(expected) != 4 or len({p['name'] for p in expected}) != 4 or
            not all(math.isfinite(p[k]) for p in expected for k in ('u','v','x_mm','y_mm'))):
        return reject('INVALID_REFERENCE')
    observed = []
    for p in expected:
        point = detect(gray, p['u'], p['v'])
        if point is None or any(math.dist(point, (q['u'], q['v'])) < 20 for q in observed):
            return reject('FOUR_MARKS_NOT_CONFIRMED')
        observed.append(dict(p, u=point[0], v=point[1]))
    result = verify(calibration, desk, observed, max_mm)
    result['reason'] = 'FOUR_MARKS_MATCH' if result['status'] == 'VALID' else 'MAPPING_OUT_OF_TOLERANCE'
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('calibration', 'desk', 'points', 'frame'):
        cli.add_argument('--' + key, type=Path, required=True)
    cli.add_argument('--max-mm', type=float, default=5.0)
    args = cli.parse_args()
    out = check(cv2.imread(str(args.frame), cv2.IMREAD_GRAYSCALE), load_calibration(args.calibration),
                json.loads(args.desk.read_text()), read_points(args.points), args.max_mm)
    out['input_sha256'] = {k: sha(getattr(args, k)) for k in ('calibration','desk','points','frame')}
    print(json.dumps(out, allow_nan=False))
    raise SystemExit(0 if out['status'] == 'VALID' else 2)
