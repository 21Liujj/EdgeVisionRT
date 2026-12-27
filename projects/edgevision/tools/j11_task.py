"""Conservative offline decision for one move-from-left-to-red task.

Inputs are J05 clearance.json and explicit time-aligned target observations.
See docs/j11-task-baseline.md. No target, region or release is inferred from PLACE.
"""
import argparse
import hashlib
import json
import math
import pathlib


MAX_GAP_S = 0.15
MAX_AGE_S = 0.25
STABLE_S = 0.4
MAX_DRIFT_MM = 5.0
EPS = 1e-6  # J05 timestamps are rounded to microseconds


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def vector(value, n):
    return isinstance(value, list) and len(value) == n and all(number(v) for v in value)


def inside(point, rect):
    x, y = point
    return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]


def decision(task, observations, evidence):
    if task is None:
        return 'UNKNOWN', 'MISSING_TASK_EVIDENCE'
    if task['cancelled'] is not False or task['operation_ended'] is not True:
        return 'UNKNOWN', 'OPERATION_NOT_ENDED'
    if task['calibration_valid'] is not True:
        return 'UNKNOWN', 'INVALID_CALIBRATION'
    candidates = task['target_candidates']
    if not isinstance(candidates, list) or len(candidates) != 1 or type(candidates[0]) is not int or candidates[0] <= 0:
        return 'UNKNOWN', 'TARGET_NOT_UNIQUE'
    target = candidates[0]
    left, red = task['left_mm'], task['red_mm']
    if (any(not vector(r, 4) or r[0] >= r[2] or r[1] >= r[3] for r in (left, red))
            or left[2] >= red[0]):
        return 'UNKNOWN', 'INVALID_REGIONS'
    session, generation = task['session'], task['generation']
    if not isinstance(session, str) or not session or type(generation) is not int or generation < 0:
        return 'UNKNOWN', 'INVALID_STREAM'
    frames = task['frames']
    if not isinstance(frames, list) or len(frames) < 2:
        return 'UNKNOWN', 'MISSING_TRAJECTORY'
    evidence.update(session=session, generation=generation, target_id=target, left_mm=left, red_mm=red)
    index = {}
    previous = None
    for f in frames:
        if f['session'] != session or type(f['generation']) is not int or f['generation'] != generation:
            return 'UNKNOWN', 'STREAM_CHANGED'
        if (type(f['track_id']) is not int or f['track_id'] != target or f['visible'] is not True
                or f['confirmed'] is not True
                or f['identity'] != 'known' or f['conflicted'] is not False):
            return 'UNKNOWN', 'TARGET_IDENTITY_UNCERTAIN'
        if type(f['frame_id']) is not int or f['frame_id'] < 0 or not number(f['t_s']) or f['t_s'] < 0:
            return 'UNKNOWN', 'INVALID_FRAME'
        if previous and (f['frame_id'] != previous['frame_id'] + 1
                         or not 0 < f['t_s'] - previous['t_s'] <= MAX_GAP_S + EPS):
            return 'UNKNOWN', 'OBSERVATION_GAP'
        if f['anchor_mm'] is not None and not vector(f['anchor_mm'], 2):
            return 'UNKNOWN', 'INVALID_ANCHOR'
        index[f['frame_id']] = f
        previous = f

    start, end = frames[0], frames[-1]
    now = task['decision_t_s']
    if not number(now) or not 0 <= now - end['t_s'] <= MAX_AGE_S + EPS:
        return 'UNKNOWN', 'STALE_OR_FUTURE_FRAME'
    if start['anchor_mm'] is None or end['anchor_mm'] is None:
        return 'UNKNOWN', 'MISSING_ENDPOINT'
    in_red = inside(end['anchor_mm'], red)
    evidence.update(first_frame=start['frame_id'], last_frame=end['frame_id'],
                    start_mm=start['anchor_mm'], end_mm=end['anchor_mm'], end_in_red=in_red)
    # Require the whole final window to be observed, stable and on one side of the red boundary.
    for f in reversed(frames):
        point = f['anchor_mm']
        if (point is None or inside(point, red) != in_red
                or math.dist(point, end['anchor_mm']) > MAX_DRIFT_MM):
            return 'UNKNOWN', 'UNSTABLE_ENDPOINT'
        if end['t_s'] - f['t_s'] >= STABLE_S - EPS:
            evidence['stable_from_frame'] = f['frame_id']
            break
    else:
        return 'UNKNOWN', 'STABILITY_WINDOW_TOO_SHORT'
    if not inside(start['anchor_mm'], left):
        return 'NOT_COMPLETED', 'START_OUTSIDE_LEFT'
    if not in_red:
        return 'NOT_COMPLETED', 'TARGET_OUTSIDE_RED'

    # The two FSM geometries can share the same event ID. Never vote or pool them.
    event_id, geometry = task['place_event_id'], task['geometry']
    matches = [o for o in observations if o.get('place_event_id') == event_id and o.get('geometry') == geometry]
    if len(matches) != 1 or geometry not in ('box', 'mask') or not isinstance(event_id, str) or not event_id:
        return 'UNKNOWN', 'PLACE_NOT_UNIQUE'
    obs = matches[0]
    evidence.update(place_event_id=event_id, geometry=geometry, clearance=obs['status'])
    if (obs['session'] != session or type(obs['generation']) is not int or obs['generation'] != generation
            or type(obs['track_id']) is not int or obs['track_id'] != target):
        return 'UNKNOWN', 'PLACE_TARGET_MISMATCH'
    if obs['status'] != 'TRACKED_HAND_CLEAR':
        return 'UNKNOWN', 'HAND_CLEARANCE_UNCONFIRMED'
    owner = obs['place_hand_id']
    if (not isinstance(owner, str) or not owner or not isinstance(obs['reliable_ids'], list)
            or owner not in obs['reliable_ids']):
        return 'UNKNOWN', 'HAND_IDENTITY_UNCERTAIN'
    parts = event_id.rsplit('/', 5)
    if (len(parts) != 6 or parts[:3] != [session, str(generation), owner] or parts[4] != 'PLACE'
            or not parts[3].isdigit() or not parts[5].isdigit()):
        return 'UNKNOWN', 'INVALID_PLACE_REFERENCE'
    for key in ('place', 'first', 'last'):
        fid, t = obs[key + '_frame'], obs[key + '_t_s']
        if type(fid) is not int or fid not in index or not number(t) or abs(index[fid]['t_s'] - t) > EPS:
            return 'UNKNOWN', 'CLEARANCE_TIME_MISMATCH'
    if (not start['frame_id'] < obs['place_frame'] < obs['first_frame'] < obs['last_frame']
            or obs['last_t_s'] - obs['first_t_s'] < STABLE_S - EPS
            or type(obs['samples']) is not int or obs['samples'] != obs['last_frame'] - obs['first_frame'] + 1
            or now - obs['last_t_s'] > MAX_AGE_S + EPS):
        return 'UNKNOWN', 'CLEARANCE_WINDOW_INVALID'
    for fid in range(obs['first_frame'], end['frame_id'] + 1):
        point = index[fid]['anchor_mm']
        if point is None or not inside(point, red) or math.dist(point, end['anchor_mm']) > MAX_DRIFT_MM:
            return 'UNKNOWN', 'CLEARANCE_OUTSIDE_STABLE_REGION'
    evidence.update(place_frame=obs['place_frame'], hand_id=owner,
                    clearance_frames=[obs['first_frame'], obs['last_frame']])
    return 'COMPLETED', 'TARGET_STABLE_IN_RED_AND_HAND_CLEAR'


def evaluate(clearance, task=None):
    evidence = {}
    if isinstance(task, dict) and task.get('cancelled') is True:
        return {'status': 'CANCELLED', 'reason': 'OPERATOR_CANCELLED', 'evidence': {'cancelled': True}}
    try:
        observations = clearance['observations']
        if not isinstance(observations, list) or any(not isinstance(o, dict) for o in observations):
            raise TypeError
        if task is None:
            evidence['observations'] = [{k: o.get(k) for k in ('place_event_id', 'geometry', 'status')}
                                        for o in observations]
        status, reason = decision(task, observations, evidence)
    except KeyError as exc:
        status, reason = 'UNKNOWN', 'MISSING_FIELD'
        evidence['missing'] = str(exc.args[0])
    except (TypeError, OverflowError):
        status, reason = 'UNKNOWN', 'INVALID_INPUT'
    return {'status': status, 'reason': reason, 'evidence': evidence}


def run(clearance_path, task_path=None, out=None):
    inputs = {'clearance': clearance_path.read_bytes()}
    if task_path is not None:
        inputs['task'] = task_path.read_bytes()
    report = evaluate(**{k: json.loads(v) for k, v in inputs.items()})
    report['input_sha256'] = {k: hashlib.sha256(v).hexdigest() for k, v in inputs.items()}
    if out is not None:
        with out.open('x', encoding='utf-8') as stream:
            stream.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clearance', type=pathlib.Path, required=True)
    parser.add_argument('--task', type=pathlib.Path)
    parser.add_argument('--out', type=pathlib.Path)
    args = parser.parse_args()
    print(json.dumps(run(args.clearance, args.task, args.out), indent=2, allow_nan=False))
