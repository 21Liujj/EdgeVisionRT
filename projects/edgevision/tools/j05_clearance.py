"""Observe 2D separation after J05 PLACE. Never infer release or task completion.

python3 -B tools/j05_clearance.py --run REPLAY_DIR --out NEW_REPORT.json
Treat box and mask FSMs as separate views of the same observations.
"""
import argparse
import hashlib
import json
import math
import pathlib
from collections import Counter, defaultdict


DWELL_S = 0.4
MAX_GAP_S = 0.15
LIMIT_S = 10.0
MIN_POINTS = 5
MIN_GAP_DIAGONAL = 0.02
MAX_JITTER_DIAGONAL = 0.01
TRACKED = 'TRACKED_HAND_CLEAR'
UNCONFIRMED = 'VISIBLE_HANDS_CLEAR_UNCONFIRMED'
NONE = 'NO_CLEARANCE_EVIDENCE'


def valid_box(box, size):
    # Body-wrist proposals may be partially outside the image.
    return (isinstance(box, list) and len(box) == 4 and all(math.isfinite(x) for x in box)
            and max(0, box[0]) < min(size[0], box[2]) and max(0, box[1]) < min(size[1], box[3]))


def gap(a, b):
    return math.hypot(max(0, b[0] - a[2], a[0] - b[2]), max(0, b[1] - a[3], a[1] - b[3]))


def target(frame, tid):
    matches = [t for t in frame['tracks'] if t['track_id'] == tid]
    if len(matches) != 1:
        return None
    t = matches[0]
    a, mask, size = t.get('anchor_px'), t.get('mask'), frame['size']
    if (t.get('confirmed') is not True or t.get('visible') is not True
            or t.get('conflicted') is not False or t.get('identity') != 'known'
            or not valid_box(t.get('box'), size) or not isinstance(mask, dict)
            or mask.get('size') != size[::-1] or not mask.get('counts')
            or not isinstance(a, list) or len(a) != 2 or not all(0 <= x < limit for x, limit in zip(a, size))):
        return None
    return t


def hands(frame):
    visible = {}
    reliable = set()
    for h in frame['hands']:
        hid = h.get('hand_id')
        if not hid or hid in visible or not valid_box(h.get('box'), frame['size']):
            return None, set()
        visible[hid] = h['box']
        flags = h.get('valid', [])
        if len(flags) == 21 and sum(v is True for v in flags) >= MIN_POINTS:
            reliable.add(hid)
    return visible, reliable


def observe(frames, by_index, i, event):
    start = frames[i]
    tid, owner, geometry = event['track_id'], event['hand_id'], event['geometry']
    info = {'place_event_id': event.get('event_id'), 'place_frame': start['frame_id'],
            'place_t_s': start['t_s'], 'session': start['session'], 'generation': start['generation'],
            'geometry': geometry, 'track_id': tid, 'place_hand_id': owner}
    initial = target(start, tid)
    if not initial or owner not in hands(start)[1]:
        return dict(info, status=NONE, reason='INVALID_PLACE_OBSERVATION')
    diagonal = math.hypot(*start['size'])
    previous, window, common = start, [], set()
    owner_continuous = True
    reason = 'INSUFFICIENT_DURATION'
    for k in range(i, len(frames)):
        f = frames[k]
        if any(f[key] != start[key] for key in ('session', 'generation', 'size')):
            return dict(info, status=NONE, reason='STREAM_CHANGED')
        if k > i and (f['frame_id'] != previous['frame_id'] + 1
                      or not 0 < f['t_s'] - previous['t_s'] <= MAX_GAP_S):
            return dict(info, status=NONE, reason='OBSERVATION_GAP')
        if f['t_s'] - start['t_s'] > LIMIT_S:
            break
        previous = f
        for e in by_index[k]:
            if e is event or e['geometry'] != geometry:
                continue
            if e['kind'] == 'CANCELLED':
                return dict(info, status=NONE, reason='CANCELLED')
            if e.get('track_id') != tid and tid not in (e.get('candidates') or []):
                continue
            if e.get('reason') == 'HAND_LOST' and e.get('hand_id') == owner:
                owner_continuous = False
            elif e['kind'] != 'WITHDRAW':
                return dict(info, status=NONE, reason=e.get('reason') or 'NEW_TARGET_EVENT')
        if k == i:
            continue
        obj = target(f, tid)
        if not obj or obj['class_id'] != initial['class_id']:
            return dict(info, status=NONE, reason='TARGET_UNRELIABLE')
        boxes, reliable = hands(f)
        if boxes is None:
            return dict(info, status=NONE, reason='INVALID_HAND_OBSERVATION')
        owner_continuous = owner_continuous and owner in boxes
        distance = min((gap(b, obj['box']) for b in boxes.values()), default=0)
        if not reliable or distance < MIN_GAP_DIAGONAL * diagonal:
            reason = 'NO_RELIABLE_HAND' if not reliable else 'HAND_NEAR_TARGET'
            window.clear()
            continue
        # A single reliable ID must span the entire window. All boxes veto it,
        # even when a nearby hand has insufficient valid keypoints.
        anchor = obj['anchor_px']
        if not (common & reliable) or any(math.dist(anchor, row[2]) > MAX_JITTER_DIAGONAL * diagonal
                                          for row in window):
            window.clear()
        common = common & reliable if window else reliable
        window.append((f['frame_id'], f['t_s'], anchor, distance))
        reason = 'INSUFFICIENT_DURATION'
        if f['t_s'] - window[0][1] >= DWELL_S - 1e-6:
            status = TRACKED if owner_continuous and owner in common else UNCONFIRMED
            return dict(info, status=status, first_frame=window[0][0], last_frame=f['frame_id'],
                        first_t_s=window[0][1], last_t_s=f['t_s'], samples=len(window),
                        reliable_ids=sorted(common), min_box_gap_px=min(r[3] for r in window),
                        anchor_diameter_px=max(math.dist(a[2], b[2]) for a in window for b in window))
    return dict(info, status=NONE, reason=reason)


def analyze(frames, events):
    # event_id includes the session and generation; frame numbers alone can repeat.
    lookup, by_index = defaultdict(list), defaultdict(list)
    for i, f in enumerate(frames):
        lookup[f['frame_id'], f['t_s']].append(i)
    for e in events:
        matches = lookup[e['frame_id'], e['t_s']]
        parts = e.get('event_id', '').rsplit('/', 5)
        if len(parts) == 6:
            matches = [i for i in matches if (frames[i]['session'], str(frames[i]['generation'])) ==
                       (parts[0], parts[1])]
        if e.get('reason') == 'SESSION_CHANGED' and not matches:
            continue  # previous stream aborted at the new stream's timestamp
        if len(matches) != 1:
            raise ValueError('Ambiguous or unmatched event frame')
        by_index[matches[0]].append(e)
    results = [observe(frames, by_index, i, event) for i in range(len(frames))
               for event in by_index[i] if event['kind'] == 'PLACE']
    totals = {g: dict(Counter(r['status'] for r in results if r['geometry'] == g))
              for g in ('box', 'mask')}
    return {'note': '2D observations only. No physical release or task outcome inferred. '
                    'Only TRACKED_HAND_CLEAR follows the placing hand. Do not sum geometries.',
            'criteria': {'dwell_s': DWELL_S, 'max_gap_s': MAX_GAP_S, 'limit_s': LIMIT_S,
                         'min_valid_points': MIN_POINTS, 'min_box_gap_image_diagonal': MIN_GAP_DIAGONAL,
                         'max_anchor_diameter_image_diagonal': MAX_JITTER_DIAGONAL},
            'counts_by_geometry': totals, 'observations': results}


def run(folder, out):
    def read(name):
        data = (folder / name).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        return [json.loads(line) for line in data.splitlines()]

    hashes = {}
    report = analyze(read('tracks.jsonl'), read('events.jsonl'))
    report['input_sha256'] = hashes
    with out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        stream.write('\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.run, args.out)['counts_by_geometry']))
