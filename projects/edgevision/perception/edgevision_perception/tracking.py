"""Instance records, desk-contact anchors and time-based ID association for J04/J05.

IDs are tracker IDs, not detector indices. An unmatched track is kept as
occluded for max_occlusion_s; an ambiguous re-association creates a new ID and
marks both as conflicted instead of guessing.
"""
import dataclasses
import math

import numpy as np
from scipy.optimize import linear_sum_assignment


def box_iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0


def mask_iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def contact_anchor(mask=None, box=None):
    """Lowest visible part of the object: candidate desk contact point (pixels)."""
    if mask is not None and mask.any():
        ys, xs = np.nonzero(mask)
        bottom = ys.max()
        band = ys >= bottom - max(2, int(0.02 * (bottom - ys.min())))
        return [float(np.median(xs[band])), float(bottom)]
    return [(box[0] + box[2]) / 2, box[3]]


@dataclasses.dataclass
class Track:
    track_id: int
    class_id: int
    box: list
    mask: object
    last_seen_s: float
    first_seen_s: float
    velocity: np.ndarray
    hits: int = 1
    conflicted: bool = False


class Tracker:
    def __init__(self, max_occlusion_s=1.5, min_score=0.3, max_cost=0.85, ambiguity=0.1):
        self.max_occlusion_s, self.min_score = max_occlusion_s, min_score
        self.max_cost, self.ambiguity = max_cost, ambiguity
        self.tracks, self.next_id, self.time = [], 1, None

    def _cost(self, track, det, t_s):
        if track.class_id != det['class_id']:
            return 1e6
        dt = t_s - track.last_seen_s
        cx = (track.box[0] + track.box[2]) / 2 + track.velocity[0] * dt
        cy = (track.box[1] + track.box[3]) / 2 + track.velocity[1] * dt
        w, h = track.box[2] - track.box[0], track.box[3] - track.box[1]
        predicted = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
        iou = box_iou(predicted, det['box'])
        dx = ((det['box'][0] + det['box'][2]) / 2 - cx) / max(w, 1)
        dy = ((det['box'][1] + det['box'][3]) / 2 - cy) / max(h, 1)
        distance = min(math.hypot(dx, dy) / 2, 1.0)
        return 0.6 * (1 - iou) + 0.4 * distance

    def update(self, t_s, detections):
        """detections: [{'box', 'class_id', 'score', optional 'mask'}]. Returns per-track states."""
        if self.time is not None and t_s <= self.time:
            raise ValueError('LATE_OR_DUPLICATE_FRAME')
        self.time = t_s
        dets = [d for d in detections if d['score'] >= self.min_score]
        self.tracks = [t for t in self.tracks if t_s - t.last_seen_s <= self.max_occlusion_s]
        cost = np.array([[self._cost(t, d, t_s) for d in dets] for t in self.tracks]).reshape(len(self.tracks),
                                                                                              len(dets))
        matched_tracks, matched_dets, conflicts = {}, set(), set()
        if cost.size:
            rows, cols = linear_sum_assignment(cost)
            assigned = dict(zip(rows.tolist(), cols.tolist()))
            for r, c in assigned.items():
                if cost[r, c] > self.max_cost:
                    continue
                rivals = [k for k in range(len(self.tracks))
                          if k != r and cost[k, c] <= self.max_cost and cost[k, c] - cost[r, c] < self.ambiguity
                          # a track with a clearly better detection of its own does not compete
                          and not (k in assigned and cost[k, assigned[k]] < cost[k, c] - self.ambiguity)]
                if rivals:
                    conflicts.update([r, *rivals])
                    continue
                matched_tracks[r] = c
                matched_dets.add(c)
        for r in conflicts:
            self.tracks[r].conflicted = True
        for r, c in matched_tracks.items():
            track, det = self.tracks[r], dets[c]
            dt = t_s - track.last_seen_s
            old = np.array([(track.box[0] + track.box[2]) / 2, (track.box[1] + track.box[3]) / 2])
            new = np.array([(det['box'][0] + det['box'][2]) / 2, (det['box'][1] + det['box'][3]) / 2])
            track.velocity = 0.5 * track.velocity + 0.5 * (new - old) / dt
            track.box, track.mask, track.last_seen_s = list(det['box']), det.get('mask'), t_s
            track.hits += 1
        for c, det in enumerate(dets):
            duplicate = any(box_iou(det['box'], dets[m]['box']) > 0.5 and det['class_id'] == dets[m]['class_id']
                            for m in matched_dets if m != c)
            if c not in matched_dets and not duplicate:
                self.tracks.append(Track(self.next_id, det['class_id'], list(det['box']), det.get('mask'), t_s, t_s,
                                         np.zeros(2)))
                self.next_id += 1
                matched_dets.add(c)
        states = []
        for track in self.tracks:
            visible = track.last_seen_s == t_s
            states.append({'track_id': track.track_id, 'class_id': track.class_id, 'box': track.box,
                           'visible': visible, 'occluded_s': t_s - track.last_seen_s,
                           'conflicted': track.conflicted,
                           'anchor_px': contact_anchor(track.mask if visible else None, track.box)})
        # A conflicted identity is reported once, then retired: keeping it would make every later
        # detection at that place ambiguous again.
        self.tracks = [t for t in self.tracks if not t.conflicted]
        return states
