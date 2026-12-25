"""J05 hand-object association and causal state machine over timestamped frames.

Frame: {session, generation, frame_id, t_s, hands: [{hand_id, points[21][2], valid[21]}],
        objects: [{track_id, class_id, box, visible, anchor_px, conflicted}], commands: []}
Distances are measured in hand sizes, so thresholds do not depend on resolution.
2D proximity is only a candidate: GRASP_CANDIDATE is not proof of a grasp, and
anything that cannot be attributed ends in UNKNOWN with a reason.
"""
import math

TIPS = (4, 8, 12, 16, 20)
DEFAULTS = {'near': 0.5, 'touch': 0.15, 'release': 0.9, 'ambiguity': 0.2, 'dwell_s': 0.2, 'grasp_s': 0.3,
            'move': 0.5, 'still': 0.08, 'still_s': 0.5, 'max_occlusion_s': 1.0, 'min_points': 5,
            'comotion_cos': 0.6, 'geometry': 'box'}
CLAIMING = ('HOLDING', 'MOVING', 'PLACED')


def suppress_duplicate_hands(hands, overlap):
    """Drop a hand box mostly contained in an earlier (higher priority) one; overlap 0 disables.
    Returns (kept, dropped). Two real hands stacked on top of each other are merged too."""
    kept, dropped = [], []
    for hand in hands:
        x1, y1, x2, y2 = hand['box']
        nested = False
        for other in kept:
            a1, b1, a2, b2 = other['box']
            inter = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
            smaller = min((x2 - x1) * (y2 - y1), (a2 - a1) * (b2 - b1))
            nested = nested or (overlap > 0 and smaller > 0 and inter / smaller > overlap)
        (dropped if nested else kept).append(hand)
    return kept, dropped


def hand_geometry(hand, min_points):
    pts = [p for p, ok in zip(hand['points'], hand['valid']) if ok]
    if len(pts) < min_points:
        return None
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    size = max(math.hypot(max(xs) - min(xs), max(ys) - min(ys)), 1.0)
    contact = [hand['points'][i] for i in TIPS if hand['valid'][i]] or pts
    return {'size': size, 'center': (sum(xs) / len(xs), sum(ys) / len(ys)), 'contact': contact}


def point_box_distance(p, box):
    dx = max(box[0] - p[0], 0, p[0] - box[2])
    dy = max(box[1] - p[1], 0, p[1] - box[3])
    return math.hypot(dx, dy)


def hand_object_distance(geometry, obj, mode='box'):
    """Closest contact point to the object, in hand sizes. mode 'mask' uses the object's
    distance_map (pixels to the nearest mask pixel) and falls back to the box without one."""
    distance_map = obj.get('distance_map') if mode == 'mask' else None
    if distance_map is None:
        return min(point_box_distance(p, obj['box']) for p in geometry['contact']) / geometry['size']
    h, w = distance_map.shape
    values = []
    for x, y in geometry['contact']:
        cx, cy = min(max(int(round(x)), 0), w - 1), min(max(int(round(y)), 0), h - 1)
        values.append(float(distance_map[cy, cx]) + math.hypot(x - cx, y - cy))
    return min(values) / geometry['size']


class Episode:
    def __init__(self):
        self.state, self.track_id, self.since, self.touch_since = 'IDLE', None, None, None
        self.near_track, self.near_since = None, None
        self.ambiguous_since, self.start_anchor, self.start_hand = None, None, None
        self.history, self.object_lost, self.hand_lost, self.number = [], None, None, 0
        self.size = 1.0
        self.armed = True  # False after UNKNOWN/CANCELLED until the hand leaves every object


class InteractionMachine:
    def __init__(self, **overrides):
        unknown = set(overrides) - set(DEFAULTS)
        if unknown:
            raise ValueError(f'UNKNOWN_PARAMETER {sorted(unknown)}')
        self.p = {**DEFAULTS, **overrides}
        if self.p['geometry'] not in ('box', 'mask'):
            raise ValueError('UNKNOWN_GEOMETRY')
        self.key = None
        self.last = None
        self.generations, self.retired = {}, set()
        self.episodes, self.emitted, self.blocked = {}, set(), set()

    def _stale(self, frame):
        """Reason to reject a frame that must not move the machine back to an older session."""
        t, n, generation = frame.get('t_s'), frame.get('frame_id'), frame.get('generation')
        if not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0 or not isinstance(n, int) or n < 0 \
                or not isinstance(generation, int):
            return 'INVALID_TIMESTAMP_OR_ID'
        if frame['session'] in self.retired:
            return 'STALE_SESSION'
        if generation < self.generations.get(frame['session'], generation):
            return 'STALE_GENERATION'
        return None

    def step(self, frame):
        """Returns (events, rejects) for one frame."""
        events = []
        reason = self._stale(frame)
        if reason:
            return events, [{'frame_id': frame.get('frame_id'), 't_s': frame.get('t_s'), 'reason': reason,
                             'session': frame.get('session'), 'generation': frame.get('generation')}]
        key = (frame['session'], frame['generation'])
        if self.key is not None and key != self.key:
            events += self._abort_all(frame, 'UNKNOWN', 'SESSION_CHANGED')
            if key[0] != self.key[0]:
                self.retired.add(self.key[0])
            self.episodes, self.blocked, self.last = {}, set(), None
        self.key = key
        self.generations[key[0]] = key[1]
        if self.last is not None and (frame['t_s'] <= self.last[0] or frame['frame_id'] <= self.last[1]):
            reason = 'DUPLICATE_FRAME' if frame['frame_id'] == self.last[1] else 'LATE_FRAME'
            return events, [{'frame_id': frame['frame_id'], 't_s': frame['t_s'], 'reason': reason}]
        self.last = (frame['t_s'], frame['frame_id'])
        if 'cancel' in frame.get('commands', []):
            events += self._abort_all(frame, 'CANCELLED', 'OPERATOR_CANCEL')
            return events, []
        objects = {o['track_id']: o for o in frame['objects']}
        hands = {h['hand_id']: h for h in frame['hands']}
        for hand_id in sorted(set(hands) | set(self.episodes)):
            episode = self.episodes.setdefault(hand_id, Episode())
            events += self._advance(frame, hand_id, episode, hands.get(hand_id), objects)
        return events, []

    def _emit(self, frame, hand_id, episode, kind, reason=None, track_id=None, evidence=None, candidates=None):
        track_id = episode.track_id if track_id is None else track_id
        dedup = (*self.key, hand_id, track_id, kind, episode.number, reason)
        if dedup in self.emitted:
            return []
        self.emitted.add(dedup)
        return [{'event_id': f'{self.key[0]}/{self.key[1]}/{hand_id}/{episode.number}/{kind}/{len(self.emitted)}',
                 'kind': kind, 'hand_id': hand_id, 'track_id': track_id, 'frame_id': frame['frame_id'],
                 't_s': frame['t_s'], 'episode': episode.number, 'reason': reason,
                 'candidates': candidates or [], 'evidence': evidence or {}}]

    def _reset(self, episode, armed=True):
        number = episode.number
        episode.__init__()
        episode.number = number
        episode.armed = armed

    def _abort_all(self, frame, kind, reason):
        events = []
        for hand_id, episode in self.episodes.items():
            if episode.state != 'IDLE':
                events += self._emit(frame, hand_id, episode, kind, reason)
                self._reset(episode, armed=False)
        return events

    def _advance(self, frame, hand_id, ep, hand, objects):
        p, t = self.p, frame['t_s']
        geometry = hand_geometry(hand, p['min_points']) if hand else None
        if geometry is None:
            if ep.state == 'IDLE':
                ep.near_since = ep.ambiguous_since = None
                return []
            ep.hand_lost = t if ep.hand_lost is None else ep.hand_lost
            if t - ep.hand_lost > p['max_occlusion_s']:
                out = self._emit(frame, hand_id, ep, 'UNKNOWN', 'HAND_LOST')
                self._reset(ep, armed=False)
                return out
            return []
        ep.hand_lost = None
        ep.size = geometry['size']
        claimed = {e.track_id for h, e in self.episodes.items() if h != hand_id and e.state in CLAIMING}
        distances = sorted((hand_object_distance(geometry, o, p['geometry']), tid) for tid, o in objects.items()
                           if o.get('visible', True) and tid not in self.blocked and o.get('identity') != 'unknown')

        if ep.state == 'APPROACH' and ep.track_id in claimed:
            out = self._emit(frame, hand_id, ep, 'UNKNOWN', 'CONTESTED_TARGET')
            self._reset(ep, armed=False)
            return out

        if ep.state == 'IDLE':
            if not ep.armed:
                # Occluded or blocked objects still count: losing sight of a touched object is not leaving it.
                if all(hand_object_distance(geometry, o, p['geometry'] if o.get('visible', True) else 'box')
                       > p['release'] for o in objects.values()):
                    ep.armed = True
                return []
            near = [(d, tid) for d, tid in distances if d <= p['near']]
            if near and near[0][1] in claimed:
                ep.number += 1
                out = self._emit(frame, hand_id, ep, 'UNKNOWN', 'TARGET_HELD_BY_OTHER_HAND', track_id=near[0][1])
                ep.armed = False
                return out
            near = [(d, tid) for d, tid in near if tid not in claimed]
            if not near:
                ep.near_since = ep.ambiguous_since = None
                return []
            if len(near) > 1 and near[1][0] - near[0][0] < p['ambiguity']:
                ep.near_since = None
                ep.ambiguous_since = t if ep.ambiguous_since is None else ep.ambiguous_since
                if t - ep.ambiguous_since >= p['dwell_s']:
                    return self._emit(frame, hand_id, ep, 'UNKNOWN', 'AMBIGUOUS_TARGET', track_id=-1,
                                      candidates=[tid for _, tid in near])
                return []
            ep.ambiguous_since = None
            target = near[0][1]
            if ep.near_track != target or ep.near_since is None:
                ep.near_track, ep.near_since = target, t
            if t - ep.near_since < p['dwell_s']:
                return []
            ep.number += 1
            ep.state, ep.track_id, ep.since = 'APPROACH', target, t
            ep.start_anchor, ep.start_hand = objects[target]['anchor_px'], geometry['center']
            return self._emit(frame, hand_id, ep, 'APPROACH', evidence={'distance_hand_sizes': round(near[0][0], 3)})

        obj = objects.get(ep.track_id)
        if obj is not None and obj.get('conflicted'):
            out = self._emit(frame, hand_id, ep, 'UNKNOWN', 'TARGET_ID_CONFLICT')
            self.blocked.add(ep.track_id)
            self._reset(ep, armed=False)
            return out
        if obj is None or not obj.get('visible', True):
            ep.object_lost = t if ep.object_lost is None else ep.object_lost
            if t - ep.object_lost > p['max_occlusion_s']:
                out = self._emit(frame, hand_id, ep, 'UNKNOWN', 'TARGET_LOST')
                self._reset(ep, armed=False)
                return out
            ep.history = []
            return []
        ep.object_lost = None
        distance = hand_object_distance(geometry, obj, p['geometry'])
        anchor = obj['anchor_px']
        ep.history = [h for h in ep.history if t - h[0] <= p['still_s'] + 1e-9] + [(t, anchor)]
        moved = math.dist(anchor, ep.start_anchor) / ep.size
        evidence = {'distance_hand_sizes': round(distance, 3), 'object_displacement_hand_sizes': round(moved, 3)}

        if ep.state in ('APPROACH', 'HOLDING') and moved > p['move']:
            ov = (anchor[0] - ep.start_anchor[0], anchor[1] - ep.start_anchor[1])
            hv = (geometry['center'][0] - ep.start_hand[0], geometry['center'][1] - ep.start_hand[1])
            norm = math.hypot(*ov) * math.hypot(*hv)
            cos = (ov[0] * hv[0] + ov[1] * hv[1]) / norm if norm > 0 else 0.0
            if ep.state == 'HOLDING' and distance <= p['release'] and cos >= p['comotion_cos'] \
                    and math.hypot(*hv) / ep.size > p['move'] / 2:
                ep.state = 'MOVING'
                ep.history = [(t, anchor)]
                return self._emit(frame, hand_id, ep, 'MOVE', evidence={**evidence, 'comotion_cos': round(cos, 3)})
            out = self._emit(frame, hand_id, ep, 'UNKNOWN', 'OBJECT_MOVED_WITHOUT_COMOTION',
                             evidence={**evidence, 'comotion_cos': round(cos, 3)})
            self._reset(ep, armed=False)
            return out

        if ep.state == 'APPROACH':
            if distance > p['release']:
                out = self._emit(frame, hand_id, ep, 'WITHDRAW', 'NO_GRASP', evidence=evidence)
                self._reset(ep)
                return out
            if distance <= p['touch']:
                ep.touch_since = t if ep.touch_since is None else ep.touch_since
                if t - ep.touch_since >= p['grasp_s']:
                    ep.state = 'HOLDING'
                    ep.start_anchor, ep.start_hand = anchor, geometry['center']
                    return self._emit(frame, hand_id, ep, 'GRASP_CANDIDATE', evidence=evidence)
            else:
                ep.touch_since = None
            return []

        if ep.state == 'HOLDING':
            if distance > p['release']:
                out = self._emit(frame, hand_id, ep, 'WITHDRAW', 'GRASP_WITHOUT_MOVE', evidence=evidence)
                self._reset(ep)
                return out
            return []

        still = len(ep.history) >= 3 and t - ep.history[0][0] >= p['still_s'] * 0.9 and \
            max(math.dist(anchor, a) for _, a in ep.history) / ep.size <= p['still']
        if ep.state == 'MOVING':
            if still:
                ep.state = 'PLACED'
                ep.start_anchor, ep.start_hand = anchor, geometry['center']
                region = frame.get('target_region_px')
                if region:
                    x1, y1, x2, y2 = region
                    evidence['anchor_in_target_region'] = x1 <= anchor[0] <= x2 and y1 <= anchor[1] <= y2
                return self._emit(frame, hand_id, ep, 'PLACE', evidence=evidence)
            return []
        if ep.state == 'PLACED':
            if moved > p['move'] and distance <= p['release']:
                ep.state = 'MOVING'
                ep.history = [(t, anchor)]
                return []
            if distance > p['release']:
                out = self._emit(frame, hand_id, ep, 'WITHDRAW', 'AFTER_PLACE', evidence=evidence)
                self._reset(ep)
                return out
        return []


def replay(frames, **parameters):
    machine = InteractionMachine(**parameters)
    events, rejects = [], []
    for frame in frames:
        new_events, new_rejects = machine.step(frame)
        events += new_events
        rejects += new_rejects
    return events, rejects
