"""Read-only J12 check: pinned RGB-D pairs, FP32 map bytes and reported target ROIs."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from j12_rgbd import COUNT, REDWOOD_PAIRS, TUM_PAIRS


def check(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), 'duplicate JSON key')
    return obj


def reject(value):
    raise ValueError('non-finite JSON number: ' + value)


def measure(raw, row, scale, label):
    """Recover order statistics via a uint16 histogram, without sorting or partition."""
    check(isinstance(row, dict), label + ' target')
    roi = row.get('roi')
    check(isinstance(roi, list) and len(roi) == 4 and all(type(v) is int for v in roi), label + ' ROI')
    x, y, u, v = roi
    check(0 <= x < u <= raw.shape[1] and 0 <= y < v <= raw.shape[0], label + ' ROI bounds')
    region = raw[y:v, x:u]
    counts = np.bincount(region.ravel(), minlength=65536)
    counts[0] = counts[65535] = 0
    cumulative = counts.cumsum()
    n = int(cumulative[-1])
    valid = 2*n >= region.size
    check(type(row.get('valid_count')) is int and row['valid_count'] == n, label + ' valid_count')
    check(row.get('valid') is valid, label + ' valid')
    check('depth_m' in row and 'near_m' in row, label + ' missing measurement')
    if not valid:
        check(row['depth_m'] is None and row['near_m'] is None, label + ' invalid depth must be null')
        return 'low_coverage' if n else 'no_depth'
    # One-based ranks: ceil(n/10) and the two middle samples (identical for odd n).
    ranks = [(n+9)//10, (n+1)//2, n//2+1]
    near, lo, hi = map(int, np.searchsorted(cumulative, ranks))
    for key, expected in [('near_m', near/scale), ('depth_m', (lo+hi)/(2*scale))]:
        check(type(row[key]) in (float, int) and row[key] == expected, label + ' ' + key)
    return 'valid_targets'


def verify(root, report):
    """Check the supplied ROIs, not detector completeness or physical sensor accuracy."""
    tum = (root/'pairs_us.json').is_file()
    count, scale, suffix = (COUNT, 5000, 'png') if tum else (5, 1000, 'jpg')
    expected = TUM_PAIRS if tum else REDWOOD_PAIRS
    check(isinstance(report, dict) and report.get('source_sha256') == expected, 'wrong RGB-D source')
    frames = report.get('frames')
    check(isinstance(frames, list) and len(frames) == count, 'frame coverage')
    hashes = {}

    def read(name):
        data = (root/name).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        return data

    if tum:
        pairs = json.loads(read('pairs_us.json'))
        check(len(pairs) == count and all(abs(d-c) < 20000 for d, c in pairs)
              and all(d < u and c < v for (d, c), (u, v) in zip(pairs, pairs[1:])), 'timestamps')
    else:
        check(read('rgbd.match').decode().splitlines() ==
              [f'depth/{i:05d}.png color/{i:05d}.jpg' for i in range(count)], 'Redwood pairing')

    # Build each possible metric value once. Reconstruct each map by table lookup.
    lut = np.arange(65536, dtype=np.float32) / np.float32(scale)
    lut[65535] = 0
    summary = dict(source_sha256=expected, frames=count, scale_units_per_m=scale, valid_pixels=0,
                   missing_pixels=0, targets=0, valid_targets=0, low_coverage=0, no_depth=0)
    for i, frame in enumerate(frames):
        label = f'frame {i}'
        check(isinstance(frame, dict) and type(frame.get('frame_id')) is int
              and frame['frame_id'] == i, label + ' missing, duplicate or reordered')
        color = cv2.imdecode(np.frombuffer(read(f'color/{i:05d}.{suffix}'), np.uint8), cv2.IMREAD_COLOR)
        raw = cv2.imdecode(np.frombuffer(read(f'depth/{i:05d}.png'), np.uint8), cv2.IMREAD_UNCHANGED)
        check(color is not None and color.shape == (480, 640, 3) and raw is not None
              and raw.shape == (480, 640) and raw.dtype == np.uint16, label + ' RGB-D layout')
        metric = np.ascontiguousarray(lut[raw], dtype='<f4')
        check(frame.get('map_sha256') == hashlib.sha256(metric).hexdigest(), label + ' map SHA-256')
        n = int(np.count_nonzero(metric))
        check('valid_pixels' not in frame or frame['valid_pixels'] == n, label + ' valid_pixels')
        summary['valid_pixels'] += n
        summary['missing_pixels'] += raw.size-n
        targets = frame.get('targets')
        check(isinstance(targets, list), label + ' missing targets')
        for j, row in enumerate(targets):
            name = f'{label} target {j}'
            result = measure(raw, row, scale, name)
            if 'frame_id' in row:
                check(type(row['frame_id']) is int and row['frame_id'] == i, name + ' frame_id')
            summary[result] += 1
            summary['targets'] += 1
    binding = hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    check(binding == expected, 'RGB-D files or pairing manifest changed')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    try:
        data = args.report.read_bytes()
        result = verify(args.root, json.loads(data, object_pairs_hook=unique, parse_constant=reject))
        print(json.dumps(dict(result, verified=True, report_sha256=hashlib.sha256(data).hexdigest())))
    except (OSError, ValueError, TypeError, cv2.error) as error:
        parser.exit(1, f'J12 verification failed: {error}\n')
