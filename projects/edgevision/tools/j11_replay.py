"""Replay one predeclared move task against J05 tracks and clearance, or run --demo.

See docs/j11-replay.md. Camera calibration is only loaded for real on-plane pixels.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import j05_clearance as j05
import j11_task as j11


class Reject(Exception):
    """The adapter cannot safely construct an input for j11_task."""


def require(ok, reason):
    if not ok:
        raise Reject(reason)


def projector(desk, intrinsics, instruction, size):
    require(instruction.get('calibration_valid') is True and desk, 'MISSING_OR_INVALID_CALIBRATION')
    require(desk['image_size'] == size and desk['units'] == 'mm', 'CALIBRATION_MISMATCH')
    if desk['direction'] == 'synthetic_identity':
        require(instruction['session'].startswith('synthetic-j11-') and intrinsics is None,
                'SYNTHETIC_CALIBRATION_FORBIDDEN')
        return lambda pixel: pixel.copy()
    require(desk['direction'] == 'undistorted_pixel_to_desk_mm', 'INVALID_MAPPING_DIRECTION')
    require(intrinsics is not None, 'MISSING_INTRINSICS')
    try:
        import cv2
        from j02_calibrate import load_calibration, locate
    except ImportError:
        raise Reject('J02_DEPENDENCY_UNAVAILABLE')
    try:
        camera = load_calibration(intrinsics)
        require(list(camera['size']) == size and camera['mode'] == desk['mode'] == instruction['mode'],
                'CAMERA_MODE_MISMATCH')
    except (cv2.error, ValueError, SystemError):
        raise Reject('INVALID_INTRINSICS')

    def project(pixel):
        try:
            point = locate(camera, desk, *pixel, 'yes', size=size, mode=instruction['mode'])
        except (cv2.error, ValueError, IndexError):
            raise Reject('INVALID_DESK')
        require(point['valid'], point['reason'])
        return [float(point['x_mm']), float(point['y_mm'])]

    return project


def build_task(rows, clearance, instruction, desk, intrinsics, evidence):
    """Use source order and explicit bounds. Never bridge a reconnect by filtering rows."""
    task = {k: instruction[k] for k in ('session', 'generation', 'geometry', 'target_candidates',
            'left_mm', 'red_mm', 'decision_t_s', 'operation_ended', 'cancelled', 'calibration_valid')}
    candidates = task['target_candidates']
    require(isinstance(candidates, list) and len(candidates) == 1 and type(candidates[0]) is int
            and candidates[0] > 0, 'TARGET_NOT_UNIQUE')
    tid = candidates[0]
    require(type(instruction['class_id']) is int and instruction['class_id'] >= 0, 'INVALID_CLASS')
    require(task['geometry'] in ('mask', 'box'), 'INVALID_GEOMETRY')
    first, last = instruction['first_frame'], instruction['last_frame']
    require(type(first) is int and type(last) is int and 0 <= first < last, 'INVALID_BOUNDS')
    bounds = {}
    for i, row in enumerate(rows):
        if (row['session'], row['generation']) == (task['session'], task['generation']):
            fid = row['frame_id']
            if fid in (first, last):
                require(fid not in bounds, 'AMBIGUOUS_BOUNDS')
                bounds[fid] = i
    require(len(bounds) == 2 and bounds[first] < bounds[last], 'MISSING_BOUNDS')
    clip = rows[bounds[first]:bounds[last] + 1]
    size = clip[0]['size']
    require(isinstance(size, list) and len(size) == 2 and all(type(x) is int and x > 0 for x in size),
            'INVALID_SIZE')
    contact = instruction['on_plane_ranges']
    require(isinstance(contact, list) and contact and all(
        isinstance(r, list) and len(r) == 2 and all(type(v) is int for v in r)
        and first <= r[0] <= r[1] <= last for r in contact), 'INVALID_CONTACT_RANGES')
    project = projector(desk, intrinsics, instruction, size)
    task['frames'] = []
    for row in clip:
        fid = row['frame_id']
        evidence['problem_frame'] = fid
        require(row['size'] == size and (row['session'], row['generation']) ==
                (task['session'], task['generation']), 'STREAM_CHANGED')
        require(type(row['t_ns']) is int and j11.number(row['t_s'])
                and abs(row['t_s'] - row['t_ns'] / 1e9) <= j11.EPS, 'INVALID_TIMESTAMP')
        obj = j05.target(row, tid)
        require(obj is not None and type(obj['track_id']) is int and type(obj['class_id']) is int
                and obj['class_id'] == instruction['class_id'], 'TARGET_IDENTITY_UNCERTAIN')
        det = obj['det_index']
        require(type(det) is int and det >= 0 and sum(
            t.get('det_index') == det for t in row['tracks'] if t.get('visible')) == 1,
            'AMBIGUOUS_TARGET_DETECTION')
        frame = {k: row[k] for k in ('session', 'generation', 'frame_id', 't_s')}
        frame.update({k: obj[k] for k in ('track_id', 'visible', 'confirmed', 'identity', 'conflicted')})
        pixel = obj['anchor_px']
        require(j11.vector(pixel, 2), 'INVALID_ANCHOR')
        frame['anchor_mm'] = project(pixel) if any(a <= fid <= b for a, b in contact) else None
        task['frames'].append(frame)
    del evidence['problem_frame']
    matches = [o for o in clearance['observations']
               if (o['geometry'], o['session'], o['generation'], o['track_id']) ==
               (task['geometry'], task['session'], task['generation'], tid)
               and first <= o['place_frame'] <= last]
    task['place_event_id'] = matches[0]['place_event_id'] if len(matches) == 1 else None
    evidence['matching_places'] = len(matches)
    return task, clip


def verify_hands(clip, evidence):
    """A hand returning after J05's first clear window must veto a positive decision."""
    owner = evidence['hand_id']
    for row in clip:
        fid = row['frame_id']
        if fid < evidence['place_frame']:
            continue
        boxes, reliable = j05.hands(row)
        require(boxes and owner in boxes, 'PLACING_HAND_LOST')
        if fid == evidence['place_frame'] or fid >= evidence['clearance_frames'][0]:
            require(owner in reliable, 'PLACING_HAND_UNRELIABLE')
        if fid >= evidence['clearance_frames'][0]:
            target = j05.target(row, evidence['target_id'])
            require(all(j05.gap(b, target['box']) >= j05.MIN_GAP_DIAGONAL * math.hypot(*row['size'])
                        for b in boxes.values()), 'HAND_NEAR_TARGET')


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')


def read_json(raw):
    def finite(text):
        number = float(text)
        require(math.isfinite(number), 'NONFINITE_INPUT')
        return number

    return json.loads(raw, parse_constant=finite, parse_float=finite)


def run(tracks, clearance, out, instruction=None, calibration=None, intrinsics=None):
    paths = {'tracks.jsonl': tracks, 'clearance.json': clearance, 'instruction.json': instruction,
             'desk.json': calibration, 'calibration.yaml': intrinsics}
    raw = {k: p.read_bytes() for k, p in paths.items() if p is not None}
    hashes = {k: hashlib.sha256(data).hexdigest() for k, data in raw.items()}
    evidence, task = {}, None
    try:
        cmd = read_json(raw['instruction.json']) if instruction else None
        if isinstance(cmd, dict) and cmd.get('cancelled') is True:
            task = {'cancelled': True}
            report = j11.evaluate({}, task)
        else:
            rows = [read_json(line) for line in raw['tracks.jsonl'].splitlines()]
            data = read_json(raw['clearance.json'])
            expected = data.get('input_sha256', {}).get('tracks.jsonl')
            evidence.update(track_frames=len(rows), tracks_sha256_match=expected == hashes['tracks.jsonl'],
                            observations=[{k: o.get(k) for k in ('place_event_id', 'geometry', 'status',
                                'track_id', 'place_hand_id', 'reliable_ids', 'reason')} for o in data['observations']])
            if rows:
                evidence['source_frame_bounds'] = [rows[0]['frame_id'], rows[-1]['frame_id']]
                evidence['visible_class_ids'] = sorted({t['class_id'] for r in rows
                                                       for t in r['tracks'] if t['visible'] is True})
            if cmd is None:
                evidence['missing'] = ['instruction', 'target_candidates', 'left_mm', 'red_mm',
                                       'on_plane_ranges', 'operation_ended', 'decision_t_s']
                if calibration is None:
                    evidence['missing'].append('calibration')
                report = j11.evaluate(data)
            else:
                require(expected and evidence['tracks_sha256_match'], 'TRACKS_HASH_MISMATCH')
                desk = read_json(raw['desk.json']) if calibration else None
                evidence['synthetic'] = bool(desk and desk.get('direction') == 'synthetic_identity')
                task, clip = build_task(rows, data, cmd, desk, intrinsics, evidence)
                report = j11.evaluate(data, task)
                if report['status'] == 'COMPLETED':
                    verify_hands(clip, report['evidence'])
    except (Reject, KeyError, AttributeError, TypeError, ValueError, OverflowError) as exc:
        task = None
        reason = str(exc) if isinstance(exc, Reject) else 'INVALID_INPUT'
        if isinstance(exc, KeyError):
            reason, evidence['missing'] = 'MISSING_FIELD', [exc.args[0]]
        report = {'status': 'UNKNOWN', 'reason': reason, 'evidence': {}}
    report['evidence'].update(evidence)
    report['input_sha256'] = hashes
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'task.json', task)
    write_json(out / 'decision.json', report)
    return report


CASES = {'correct': 'COMPLETED', 'wrong_object': 'NOT_COMPLETED', 'held': 'UNKNOWN',
         'occluded': 'UNKNOWN', 'cancelled': 'CANCELLED'}


def rectangle_mask(box):
    """A 320x240 binary rectangle in COCO column-major compressed RLE."""
    x0, y0, x1, y1 = box
    height = y1 - y0
    runs = [x0 * 240 + y0, height] + [240 - height, height] * (x1 - x0 - 1)
    runs.append(320 * 240 - sum(runs))
    chars = []
    for i, run in enumerate(runs):
        value = run - runs[i - 2] if i > 2 else run
        while True:
            low = value & 31
            value >>= 5
            more = value != (-1 if low & 16 else 0)
            chars.append(chr(48 + low + (32 if more else 0)))
            if not more:
                break
    return {'size': [240, 320], 'counts': ''.join(chars)}


def fixture(folder, case):
    """Write two synthetic cups, one hand and J05 events. Derive clearance from the files."""
    folder.mkdir(parents=True, exist_ok=False)
    session = 'synthetic-j11-' + case
    actor = 8 if case == 'wrong_object' else 7
    instruction = dict(session=session, generation=1, geometry='mask', class_id=41, target_candidates=[7],
                       first_frame=1, last_frame=11, on_plane_ranges=[[1, 2], [5, 11]],
                       left_mm=[0, 0, 80, 210], red_mm=[200, 0, 297, 210], calibration_valid=True,
                       decision_t_s=1.05, operation_ended=case != 'held', cancelled=case == 'cancelled')
    write_json(folder / 'instruction.json', instruction)
    write_json(folder / 'desk.json', dict(direction='synthetic_identity', image_size=[320, 240], units='mm'))
    with (folder / 'tracks.jsonl').open('x', encoding='utf-8', newline='\n') as stream:
        for fid, moving_x in enumerate([40, 40, 100, 175] + [240] * 7, 1):
            tracks = []
            for tid, y in ((7, 110), (8, 190)):
                x = moving_x if tid == actor else 40
                box = [x - 12, y - 36, x + 12, y + 1]
                hidden = tid == 7 and case == 'occluded' and fid == 3
                tracks.append(dict(track_id=tid, class_id=41, anchor_px=[x, y], box=box,
                                   identity='known', confirmed=True, conflicted=False, visible=not hidden,
                                   score=None if hidden else .95, det_index=None if hidden else tid - 7,
                                   mask=None if hidden else rectangle_mask(box)))
            hx = moving_x
            hy = (92 if actor == 7 else 172) if fid <= 5 or case == 'held' else 30
            hand = dict(hand_id='h1', source='synthetic', box=[hx - 15, hy - 15, hx + 15, hy + 15],
                        det_score=.95, keypoints=[[hx, hy, .95]] * 21, valid=[True] * 21)
            row = dict(session=session, generation=1, frame_id=fid, t_s=(fid - 1) / 10,
                       t_ns=(fid - 1) * 100000000, size=[320, 240], hand_ids=['h1'],
                       hands=[hand], association=[], tracks=tracks)
            stream.write(json.dumps(row) + '\n')
    with (folder / 'events.jsonl').open('x', encoding='utf-8', newline='\n') as stream:
        for geometry in ('mask', 'box'):
            event = dict(event_id=session + '/1/h1/1/PLACE/1', kind='PLACE', hand_id='h1', track_id=actor,
                         frame_id=5, t_s=.4, episode=1, reason=None, candidates=[], evidence={}, geometry=geometry)
            stream.write(json.dumps(event) + '\n')
    j05.run(folder, folder / 'clearance.json')


def demo(out):
    out.mkdir(parents=True, exist_ok=False)
    summary = {}
    for name, expected in CASES.items():
        folder = out / name
        fixture(folder, name)
        report = run(folder / 'tracks.jsonl', folder / 'clearance.json', folder / 'replay',
                     folder / 'instruction.json', folder / 'desk.json')
        summary[name] = dict(expected=expected, status=report['status'], reason=report['reason'])
    write_json(out / 'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    for arg in ('tracks', 'clearance', 'instruction', 'calibration', 'intrinsics'):
        parser.add_argument('--' + arg, type=Path)
    args = parser.parse_args()
    if args.demo:
        if any([args.tracks, args.clearance, args.instruction, args.calibration, args.intrinsics]):
            parser.error('--demo takes only --out')
        result = demo(args.out)
        print(json.dumps(result, indent=2))
        if any(x['status'] != x['expected'] for x in result.values()):
            raise SystemExit(1)
    else:
        if not args.tracks or not args.clearance:
            parser.error('provide --tracks and --clearance, or --demo')
        print(json.dumps(run(args.tracks, args.clearance, args.out, args.instruction,
                             args.calibration, args.intrinsics), indent=2, allow_nan=False))
