"""Synthetic J05 trajectories with expected outcomes. Fixtures, never perception evidence."""
import math

FPS = 20
HAND_SHAPE = [(0, 0), (-8, -6), (-14, -12), (-18, -18), (-20, -24), (-6, -20), (-7, -30), (-8, -36), (-8, -42),
              (0, -21), (0, -32), (0, -39), (0, -45), (6, -20), (7, -30), (8, -36), (8, -41), (11, -17),
              (13, -25), (15, -30), (16, -35)]  # MediaPipe / COCO-WholeBody hand order, pixels


def hand(tip_target, hand_id='h1', valid=True):
    """Place the hand so its middle fingertip lands on tip_target."""
    ox, oy = tip_target[0] - HAND_SHAPE[12][0], tip_target[1] - HAND_SHAPE[12][1]
    return {'hand_id': hand_id, 'points': [[ox + x, oy + y] for x, y in HAND_SHAPE], 'valid': [valid] * 21}


def obj(track_id, x, y, visible=True, conflicted=False, size=40):
    box = [x - size / 2, y - size, x + size / 2, y]
    return {'track_id': track_id, 'class_id': 41, 'box': box, 'visible': visible,
            'anchor_px': [x, y], 'conflicted': conflicted}


def lerp(a, b, u):
    u = min(max(u, 0.0), 1.0)
    return (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)


FAR = (500, 500)
CUP = (200, 200)


def sequence(duration, hand_at, objects_at, session='s1', generation=1, hand_visible=lambda t: True,
             commands_at=None):
    frames = []
    for n in range(int(duration * FPS)):
        t = n / FPS
        hands = [hand(hand_at(t))] if hand_visible(t) else []
        frames.append({'session': session, 'generation': generation, 'frame_id': n + 1, 't_s': t, 'hands': hands,
                       'objects': objects_at(t), 'commands': commands_at(t) if commands_at else []})
    return frames


def _pick_and_place(dest=(330, 200), lost=None, conflict_at=None, commands_at=None):
    """Approach (0-1 s), hold (1-1.6 s), carry (1.6-2.6 s), rest (2.6-3.4 s), withdraw."""
    def cup_position(t):
        return lerp(CUP, dest, (t - 1.6) / 1.0)

    def hand_at(t):
        grip = (cup_position(t)[0], cup_position(t)[1] - 20)
        if t < 1.0:
            return lerp(FAR, grip, t)
        if t < 3.4:
            return grip
        return lerp(grip, FAR, t - 3.4)

    def objects_at(t):
        x, y = cup_position(t)
        visible = not (lost and lost[0] <= t < lost[1])
        return [obj(1, x, y, visible=visible, conflicted=conflict_at is not None and t >= conflict_at)]
    return sequence(4.6, hand_at, objects_at, commands_at=commands_at)


def scenarios():
    """name -> (frames, expected [(kind, reason)])"""
    full = [('APPROACH', None), ('GRASP_CANDIDATE', None), ('MOVE', None), ('PLACE', None),
            ('WITHDRAW', 'AFTER_PLACE')]
    cases = {'pick_and_place': (_pick_and_place(), full),
             'short_occlusion_recovers': (_pick_and_place(lost=(1.8, 2.3)), full),
             'long_occlusion_unknown': (_pick_and_place(lost=(2.1, 3.4)),
                                        [('APPROACH', None), ('GRASP_CANDIDATE', None), ('MOVE', None),
                                         ('UNKNOWN', 'TARGET_LOST')]),
             'id_conflict_unknown': (_pick_and_place(conflict_at=2.0),
                                     [('APPROACH', None), ('GRASP_CANDIDATE', None), ('MOVE', None),
                                      ('UNKNOWN', 'TARGET_ID_CONFLICT')]),
             'operator_cancel': (_pick_and_place(commands_at=lambda t: ['cancel'] if abs(t - 2.0) < 1e-9 else []),
                                 [('APPROACH', None), ('GRASP_CANDIDATE', None), ('MOVE', None),
                                  ('CANCELLED', 'OPERATOR_CANCEL')])}
    # Near the object for less than dwell_s (0.2 s).
    passing = sequence(1.0, lambda t: (-100 + 900 * t, 180), lambda t: [obj(1, *CUP)])
    cases['fast_pass_no_event'] = (passing, [])
    near_pass = sequence(4.0, lambda t: (110 + 60 * t, 120), lambda t: [obj(1, *CUP)])
    cases['slow_pass_above_approach_then_withdraw'] = (near_pass, [('APPROACH', None), ('WITHDRAW', 'NO_GRASP')])
    # Sliding across the object is indistinguishable from touching in 2D; only object motion can confirm.
    slide = sequence(4.0, lambda t: (110 + 60 * t, 180), lambda t: [obj(1, *CUP)])
    cases['slow_slide_over_is_only_a_candidate'] = (slide, [('APPROACH', None), ('GRASP_CANDIDATE', None),
                                                            ('WITHDRAW', 'GRASP_WITHOUT_MOVE')])
    between = sequence(1.5, lambda t: (200, 190), lambda t: [obj(1, 165, 200), obj(2, 235, 200)])
    cases['two_targets_ambiguous'] = (between, [('UNKNOWN', 'AMBIGUOUS_TARGET')])
    hover = sequence(2.0, lambda t: (CUP[0], CUP[1] - 20) if t < 1.0 else (CUP[0], CUP[1] - 20 - 150 * (t - 1.0)),
                     lambda t: [obj(1, *CUP)])
    cases['touch_and_leave'] = (hover, [('APPROACH', None), ('GRASP_CANDIDATE', None),
                                        ('WITHDRAW', 'GRASP_WITHOUT_MOVE')])
    moved_alone = sequence(2.0, lambda t: (CUP[0], CUP[1] - 20), lambda t: [obj(1, CUP[0] + 80 * max(t - 1.0, 0),
                                                                                CUP[1])])
    cases['object_moves_without_hand'] = (moved_alone, [('APPROACH', None), ('GRASP_CANDIDATE', None),
                                                        ('UNKNOWN', 'OBJECT_MOVED_WITHOUT_COMOTION')])
    hold = lambda t: (CUP[0], CUP[1] - 20)
    lost_hand = sequence(2.5, hold, lambda t: [obj(1, *CUP)], hand_visible=lambda t: t < 1.0)
    cases['hand_lost_unknown'] = (lost_hand, [('APPROACH', None), ('GRASP_CANDIDATE', None), ('UNKNOWN', 'HAND_LOST')])
    return cases
