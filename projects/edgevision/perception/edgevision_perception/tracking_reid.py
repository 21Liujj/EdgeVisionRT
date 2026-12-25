"""Same-class instance tracking with optional Kalman motion, mask/appearance cost,
track confirmation and lost-track re-identification (J04). Every feature is a switch;
all switches off behaves like a greedy box tracker without identity recovery.

Outputs never guess: when two identities explain a detection about equally well the
detection gets a new ID marked identity='unknown'.
"""
import dataclasses

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from edgevision_perception.tracking import box_iou, contact_anchor


@dataclasses.dataclass(frozen=True)
class TrackConfig:
    kalman: bool = True
    mask_cost: bool = True
    appearance: bool = True
    confirm_hits: int = 3       # 1 disables tentative tracks
    reid: bool = True
    min_score: float = 0.3
    max_coast_s: float = 0.5    # predicted association window
    max_lost_s: float = 4.0     # re-identification window
    gate: float = 0.85
    reid_appearance: float = 0.35  # max histogram distance for re-identification
    reid_margin: float = 0.1       # best must beat the runner-up by this much
    reid_speed: float = 2.0        # object widths per second reachable while unseen
    ambiguity: float = 0.08
    appearance_gate: float = None  # forbid matching a full-size detection whose appearance differs more


def appearance_of(image, mask):
    """Hue-saturation histogram of the masked pixels, L1 normalised."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], mask.astype(np.uint8), [16, 8], [0, 180, 0, 256]).astype(np.float32).ravel()
    total = hist.sum()
    return hist / total if total > 0 else None


def appearance_distance(a, b):
    """Hellinger distance in [0,1]."""
    if a is None or b is None:
        return None
    return float(np.sqrt(max(0.0, 1.0 - np.sum(np.sqrt(a * b)))))


class Kalman:
    """Constant velocity on (cx, cy), slowly varying (w, h)."""

    def __init__(self, box):
        cx, cy, w, h = _cwh(box)
        self.x = np.array([cx, cy, w, h, 0.0, 0.0])
        self.p = np.diag([10.0, 10.0, 10.0, 10.0, 1e3, 1e3])

    def predict(self, dt):
        f = np.eye(6)
        f[0, 4] = f[1, 5] = dt
        size = max(self.x[2], self.x[3], 1.0)
        q = np.diag([(0.05 * size) ** 2] * 4 + [(2.0 * size) ** 2] * 2) * dt
        self.x = f @ self.x
        self.p = f @ self.p @ f.T + q

    def update(self, box, partial=False):
        cx, cy, w, h = _cwh(box)
        size = max(w, h, 1.0)
        noise = (0.05 * size) ** 2
        r = np.diag([noise, noise, noise, noise])
        if partial:  # an occluded box says little about size and centre
            r = np.diag([noise * 25, noise * 25, noise * 400, noise * 400])
        h_m = np.eye(4, 6)
        y = np.array([cx, cy, w, h]) - h_m @ self.x
        s = h_m @ self.p @ h_m.T + r
        k = self.p @ h_m.T @ np.linalg.inv(s)
        self.x = self.x + k @ y
        self.p = (np.eye(6) - k @ h_m) @ self.p

    def box(self):
        cx, cy, w, h = self.x[:4]
        return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def _cwh(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1]


def shifted_mask_iou(mask_a, box_a, mask_b, box_b):
    """IoU after moving mask_a so its box centre matches box_b's centre."""
    dx = int(round(_cwh(box_b)[0] - _cwh(box_a)[0]))
    dy = int(round(_cwh(box_b)[1] - _cwh(box_a)[1]))
    h, w = mask_a.shape
    moved = np.zeros_like(mask_a)
    ys0, ys1 = max(0, dy), min(h, h + dy)
    xs0, xs1 = max(0, dx), min(w, w + dx)
    if ys1 > ys0 and xs1 > xs0:
        moved[ys0:ys1, xs0:xs1] = mask_a[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
    union = np.logical_or(moved, mask_b).sum()
    return float(np.logical_and(moved, mask_b).sum() / union) if union else 0.0


class _Track:
    def __init__(self, track_id, det, t_s, identity):
        self.id, self.class_id = track_id, det['class_id']
        self.box, self.mask = list(det['box']), det.get('mask')
        self.kalman = Kalman(self.box)
        self.appearance = det.get('appearance')
        self.first, self.last = t_s, t_s
        self.hits, self.confirmed = 1, False
        self.identity = identity
        self.area = (self.box[2] - self.box[0]) * (self.box[3] - self.box[1])


class RecoveringTracker:
    def __init__(self, config=TrackConfig()):
        self.c = config
        self.tracks, self.next_id, self.time = [], 1, None

    def _predicted(self, track, t_s):
        if not self.c.kalman:
            return track.box
        clone = Kalman(track.box)
        clone.x, clone.p = track.kalman.x.copy(), track.kalman.p.copy()
        clone.predict(t_s - track.last)
        return clone.box()

    def _cost(self, track, det, t_s):
        if track.class_id != det['class_id']:
            return np.inf
        predicted = self._predicted(track, t_s)
        overlap = box_iou(predicted, det['box'])
        if self.c.mask_cost and track.mask is not None and det.get('mask') is not None:
            overlap = 0.5 * overlap + 0.5 * shifted_mask_iou(track.mask, track.box, det['mask'], predicted)
        (px, py, pw, ph), (dx, dy, _, _) = _cwh(predicted), _cwh(det['box'])
        distance = min(np.hypot((dx - px) / max(pw, 1), (dy - py) / max(ph, 1)) / 2, 1.0)
        cost = 0.6 * (1 - overlap) + 0.4 * distance
        if self.c.appearance:
            d = appearance_distance(track.appearance, det.get('appearance'))
            if d is not None:
                area = (det['box'][2] - det['box'][0]) * (det['box'][3] - det['box'][1])
                if self.c.appearance_gate is not None and d > self.c.appearance_gate and area >= 0.65 * track.area:
                    return np.inf
                cost = 0.75 * cost + 0.25 * d
        return cost

    def _associate(self, candidates, dets, free, t_s):
        """Hungarian on one cascade level; returns matches and tracks in conflict."""
        matches, conflicts = [], set()
        if not candidates or not free:
            return matches, conflicts
        cost = np.array([[self._cost(t, dets[d], t_s) for d in free] for t in candidates])
        big = 1e6
        rows, cols = linear_sum_assignment(np.where(np.isfinite(cost), cost, big))
        assigned = dict(zip(rows.tolist(), cols.tolist()))
        for r, c in assigned.items():
            if not np.isfinite(cost[r, c]) or cost[r, c] > self.c.gate:
                continue
            rivals = [k for k in range(len(candidates)) if k != r and np.isfinite(cost[k, c])
                      and cost[k, c] <= self.c.gate and cost[k, c] - cost[r, c] < self.c.ambiguity
                      and not (k in assigned and cost[k, assigned[k]] < cost[k, c] - self.c.ambiguity)]
            if rivals:
                conflicts.update(candidates[i].id for i in [r, *rivals])
                continue
            matches.append((candidates[r], free[c]))
        return matches, conflicts

    def _update(self, track, det, t_s, clean):
        partial = (det['box'][2] - det['box'][0]) * (det['box'][3] - det['box'][1]) < 0.65 * track.area
        track.kalman.predict(t_s - track.last)
        track.kalman.update(det['box'], partial)
        track.box, track.mask, track.last = list(det['box']), det.get('mask'), t_s
        track.hits += 1
        if track.hits >= self.c.confirm_hits:
            track.confirmed = True
        if not partial:
            track.area = 0.8 * track.area + 0.2 * (det['box'][2] - det['box'][0]) * (det['box'][3] - det['box'][1])
            if clean and det.get('appearance') is not None:
                track.appearance = det['appearance'] if track.appearance is None else \
                    0.9 * track.appearance + 0.1 * det['appearance']

    def _reidentify(self, det, lost, t_s):
        """Returns (track, None) for a unique confident match, (None, 'ambiguous') or (None, None)."""
        scored = []
        for track in lost:
            if track.class_id != det['class_id']:
                continue
            d = appearance_distance(track.appearance, det.get('appearance'))
            if d is None or d > self.c.reid_appearance:
                continue
            (x0, y0, w0, _), (x1, y1, _, _) = _cwh(track.box), _cwh(det['box'])
            gap = t_s - track.last
            reach = self.c.reid_speed * max(w0, 1) * gap + max(w0, 1)
            if np.hypot(x1 - x0, y1 - y0) > reach:
                continue
            scored.append((d, track.id, track))
        if not scored:
            return None, None
        scored.sort()
        if len(scored) > 1 and scored[1][0] - scored[0][0] < self.c.reid_margin:
            return None, 'ambiguous'
        return scored[0][2], None

    def update(self, t_s, detections):
        if self.time is not None and t_s <= self.time:
            raise ValueError('LATE_OR_DUPLICATE_FRAME')
        self.time = t_s
        dets = [d for d in detections if d['score'] >= self.c.min_score]
        self.tracks = [t for t in self.tracks
                       if t_s - t.last <= (self.c.max_lost_s if self.c.reid and t.confirmed else self.c.max_coast_s)]
        active = [t for t in self.tracks if t_s - t.last <= self.c.max_coast_s]
        free = list(range(len(dets)))
        clean = [all(box_iou(d['box'], e['box']) < 0.1 for e in dets if e is not d) for d in dets]
        conflicted = set()
        # Confirmed tracks claim detections before tentative ones.
        for level in ([t for t in active if t.confirmed], [t for t in active if not t.confirmed]):
            matches, conflicts = self._associate(level, dets, free, t_s)
            conflicted |= conflicts
            for track, index in matches:
                self._update(track, dets[index], t_s, clean[index])
                free.remove(index)
        for index in free:
            det = dets[index]
            if any(t.last == t_s and box_iou(det['box'], t.box) > 0.5 and t.class_id == det['class_id']
                   for t in self.tracks):
                continue  # duplicate detection of a matched object
            identity = 'known'
            if self.c.reid:
                lost = [t for t in self.tracks if t.confirmed and t.last < t_s and t.id not in conflicted]
                track, reason = self._reidentify(det, lost, t_s)
                if track is not None:
                    track.kalman = Kalman(det['box'])
                    self._update(track, det, t_s, clean[index])
                    continue
                if reason == 'ambiguous':
                    identity = 'unknown'
            if any(box_iou(det['box'], t.box) > 0.3 and t.id in conflicted for t in self.tracks):
                identity = 'unknown'
            self.tracks.append(_Track(self.next_id, det, t_s, identity))
            self.tracks[-1].confirmed = self.c.confirm_hits <= 1
            self.next_id += 1
        states = []
        for track in self.tracks:
            visible = track.last == t_s
            states.append({'track_id': track.id, 'class_id': track.class_id, 'box': list(track.box),
                           'visible': visible, 'occluded_s': t_s - track.last, 'conflicted': track.id in conflicted,
                           'confirmed': track.confirmed, 'identity': track.identity,
                           'anchor_px': contact_anchor(track.mask if visible else None, track.box)})
        self.tracks = [t for t in self.tracks if t.id not in conflicted]
        return states
