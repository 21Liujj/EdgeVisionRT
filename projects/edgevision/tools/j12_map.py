"""A registered depth attachment for ONE RGB frame. All distances are camera Z."""
from dataclasses import dataclass
import math

import numpy as np

from j12_rgbd import Depth


@dataclass(frozen=True)
class Pair:
    raw: np.ndarray
    frame_id: int
    units_per_m: int
    registered: bool
    color_us: int = None
    depth_us: int = None
    matched_by_manifest: bool = False


def center_roi(box, shape):
    """Use the inner half of an original-image xyxy detection, half-open end."""
    h, w = shape
    left, top, right, bottom = box
    if not (0 <= left < right <= w and 0 <= top < bottom <= h):
        raise ValueError('BOX_OUTSIDE_RGB')
    dx, dy = (right-left)/4, (bottom-top)/4
    return (math.floor(left+dx), math.floor(top+dy),
            math.ceil(right-dx), math.ceil(bottom-dy))


class Surface:
    """Strict timestamp pairing or an explicit, pre-validated paired dataset manifest."""
    def __init__(self):
        self.last = -1
        self.last_stamps = None

    def step(self, frame_id, shape, pair, detections=()):
        def reject(reason):
            return dict(frame_id=frame_id, valid=False, reason=reason, map_m=None,
                        center=None, targets=[], skew_us=None, valid_pixels=0)

        if type(frame_id) is not int or frame_id <= self.last:
            return reject('STALE_FRAME')
        self.last = frame_id
        if pair is None:
            return reject('NO_SENSOR')
        if type(pair.frame_id) is not int or pair.frame_id != frame_id:
            return reject('FRAME_MISMATCH')
        if pair.registered is not True:
            return reject('UNREGISTERED')
        depth = pair.raw
        if (not isinstance(depth, np.ndarray) or depth.shape != tuple(shape) or depth.ndim != 2
                or not depth.size or depth.dtype != np.uint16):
            return reject('BAD_DEPTH')
        if type(pair.units_per_m) is not int or not 1 <= pair.units_per_m <= 65535:
            return reject('BAD_SCALE')
        stamps = (pair.color_us, pair.depth_us)
        skew = None
        if stamps == (None, None) and pair.matched_by_manifest is True:
            pairing = 'manifest'
        else:
            if any(type(t) is not int or t < 0 for t in stamps):
                return reject('MISSING_TIMESTAMP')
            skew = abs(stamps[0]-stamps[1])
            if skew >= 20000:
                return reject('SKEW')
            if self.last_stamps and any(t <= prev for t, prev in zip(stamps, self.last_stamps)):
                return reject('REPEATED_SAMPLE')
            self.last_stamps = stamps
            pairing = 'timestamp'

        # A single owned map per frame. Invalid pixels remain zero and are never distances.
        meters = depth.astype('<f4')
        meters[depth == 65535] = 0
        meters /= np.float32(pair.units_per_m)
        meters.flags.writeable = False
        valid = int(np.count_nonzero(meters))
        if not valid:
            return reject('NO_DEPTH')

        def measure(roi=None):
            return Depth().step(depth, frame_id, scale=pair.units_per_m, roi=roi)

        targets = []
        for anchor, cls, score, *box in detections:
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            row = measure(center_roi(box, shape))
            targets.append(dict(row, class_id=cls, anchor=anchor, confidence=score))
        return dict(frame_id=frame_id, valid=True, reason='OK', map_m=meters,
                    valid_pixels=valid, center=measure(), targets=targets,
                    skew_us=skew, pairing=pairing)
