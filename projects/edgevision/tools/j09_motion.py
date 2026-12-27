"""Bounded grayscale propagation. Any rejected box requests same-frame detection."""
import math

from j09_adaptive import LIMITS


def _check_frames(cv, old, new, tracks):
    if old is None or new is None or old.shape != new.shape or len(old.shape) != 2:
        return 'frame'
    if not tracks:
        return 'empty'
    if cv.mean(cv.absdiff(old, new))[0] > LIMITS['scene_mean']:
        return 'scene'
    height, width = old.shape
    for t in tracks:
        x, y, u, v = t['box']
        if not (0 <= x < u <= width and 0 <= y < v <= height):
            return 'border'
    return None


def _move(track, dx, dy, shape):
    height, width = shape
    x, y, u, v = track['box']
    area = (u-x)*(v-y)
    x, y, u, v = x+dx, y+dy, u+dx, v+dy
    if max(-x, -y, u-width, v-height) > 2:
        return None
    x, y, u, v = max(0, x), max(0, y), min(width, u), min(height, v)
    if u <= x or v <= y or (u-x)*(v-y) < .95*area:
        return None
    return dict(track, box=[x, y, u, v], anchor_px=[(x+u)/2, v], score=None)


def sync(tracker, moved):
    """Update only association geometry. Detector hits and last detection time stay fixed."""
    updates = {}
    for t in moved:
        key = t['track_id']
        active = tracker.active.get(key)
        if active is None or key in updates or active['cls'] != t['class_id']:
            raise ValueError('inconsistent track identity')
        updates[key] = list(t['box'])
    for key, box in updates.items():
        tracker.active[key]['box'] = box


def transport(cv, np, old, new, tracks, strict=False):
    """Match the original batched 3x3 pyramidal LK and forward/backward gates."""
    reason = _check_frames(cv, old, new, tracks)
    if reason:
        return None, reason
    boxes = np.array([t['box'] for t in tracks], np.float32)
    grid = np.array([(x, y) for x in (.25, .5, .75) for y in (.25, .5, .75)], np.float32)
    p = (boxes[:, None, :2] + grid*(boxes[:, None, 2:]-boxes[:, None, :2])).reshape(-1, 1, 2)
    try:
        q, good, err = cv.calcOpticalFlowPyrLK(old, new, p, None, winSize=(15, 15), maxLevel=2)
        if q is None or not np.isfinite(q).all():
            return None, 'flow'
        back, valid, _ = cv.calcOpticalFlowPyrLK(new, old, q, None, winSize=(15, 15), maxLevel=2)
    except cv.error:
        return None, 'flow'
    if back is None or good is None or valid is None or err is None:
        return None, 'flow'
    ok = ((good == 1) & (valid == 1) & (err < 20)
          & (np.linalg.norm(back-p, axis=2) <= LIMITS['fb_px']))
    moved = []
    for t, shifts, keep in zip(tracks, (q-p).reshape(-1, 9, 2), ok.reshape(-1, 9)):
        if keep.sum() < LIMITS['inliers']:
            return None, 'flow'
        d = np.median(shifts[keep], axis=0)
        if (np.linalg.norm(d) > LIMITS['max_motion_px'] or
                np.sum(np.linalg.norm(shifts[keep]-d, axis=1) <= 2) < LIMITS['inliers']):
            return None, 'motion'
        if strict:
            x,y,u,v = t['box']
            dx,dy = map(float,d)
            if not (0 <= x+dx < u+dx <= old.shape[1] and 0 <= y+dy < v+dy <= old.shape[0]):
                return None, 'border'
        item = _move(t, float(d[0]), float(d[1]), old.shape)
        if item is None:
            return None, 'border'
        moved.append(item)
    return moved, 'track'


def template(cv, np, old, new, tracks):
    """Alternative without LK. Search a small center patch with normalized correlation."""
    reason = _check_frames(cv, old, new, tracks)
    if reason:
        return None, reason
    height, width = old.shape
    radius = LIMITS['max_motion_px'] + 2  # Detect peaks just beyond the allowed motion.
    moved = []
    for t in tracks:
        x, y, u, v = t['box']
        w, h = min(24, int(u)-math.ceil(x)), min(24, int(v)-math.ceil(y))
        if min(w, h) < 8:
            return None, 'texture'
        x, y = (math.ceil(x)+int(u)-w)//2, (math.ceil(y)+int(v)-h)//2
        patch = old[y:y+h, x:x+w]
        if cv.meanStdDev(patch)[1][0, 0] < 8:
            return None, 'texture'
        left, top = max(0, x-radius), max(0, y-radius)
        roi = new[top:min(height, y+h+radius), left:min(width, x+w+radius)]
        scores = cv.matchTemplate(roi, patch, cv.TM_CCOEFF_NORMED)
        if not np.isfinite(scores).all():
            return None, 'match'
        _, best, _, (a, b) = cv.minMaxLoc(scores)
        if best < .80:
            return None, 'match'
        # Ignore the winning peak's immediate neighborhood when testing uniqueness.
        scores[max(0, b-2):b+3, max(0, a-2):a+3] = -1
        if best - cv.minMaxLoc(scores)[1] < .10:
            return None, 'ambiguous'
        dx, dy = left+a-x, top+b-y
        if math.hypot(dx, dy) > LIMITS['max_motion_px']:
            return None, 'motion'
        item = _move(t, dx, dy, old.shape)
        if item is None:
            return None, 'border'
        moved.append(item)
    return moved, 'track'
