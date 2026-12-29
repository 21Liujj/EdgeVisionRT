"""Explain the first post-PLACE separation window in an unlabelled J14 replay.

No camera, model or ROS runtime. Use --mcap for independent CDR readback.
"""
import argparse
from collections import Counter
from itertools import groupby, zip_longest
import math
from pathlib import Path
import sys
import tempfile

import j05_clearance as clearance
from j09_object_score import iou
import j11_replay
from j14_run import check, digest, read, verify, write

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ros2/edgevision_replay/scripts'))
import j07_replay as ros


def compare_messages(records, decoded):
    """Check physical order, ROS type, synthetic bag time, source data and decision."""
    counts = Counter()
    for n, (expected, actual) in enumerate(zip_longest(records, decoded)):
        check(expected is not None and actual is not None, f'bag length mismatch at {n}')
        stamp, topic, fields = expected
        schema, channel, message, obj = actual
        check(channel.topic == ros.PREFIX + topic and channel.message_encoding == 'cdr'
              and schema.name == 'edgevision_interfaces/msg/' + ros.TYPES[topic]
              and schema.encoding == 'ros2msg' and message.log_time == stamp,
              f'bag channel or timestamp mismatch at {n}')
        header = dict(frame_id='camera_optical_frame' if topic != 'decision' else '',
                      stamp=dict(sec=0, nanosec=0))
        ros.match(obj, dict(fields, header=header), f'{topic}[{n}]')
        counts[topic] += 1
    return dict(counts)


def decode_bag(root, records):
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    files = list((root / 'bag').glob('*.mcap'))
    check(len(files) == 1, 'expected one MCAP file')
    with files[0].open('rb') as stream:
        reader = make_reader(stream, validate_crcs=True, decoder_factories=[DecoderFactory()])
        counts = compare_messages(records, reader.iter_decoded_messages(log_time_order=False))
    return dict(sha256=digest(files[0]), decoded=counts)


def sample(frame, track, owner):
    obj = clearance.target(frame, track)
    boxes, reliable = clearance.hands(frame)
    check(obj is not None and boxes is not None, 'invalid frame inside separation trace')
    points = next((sum(h['valid']) for h in frame['hands'] if h['hand_id'] == owner), None)
    distance = min((clearance.gap(b, obj['box']) for b in boxes.values()), default=None)
    far = distance is not None and distance >= clearance.MIN_GAP_DIAGONAL * math.hypot(*frame['size'])
    # Visible boxes still veto separation when their keypoints are unreliable.
    key = (sorted(boxes), sorted(reliable), far)
    return key, frame['frame_id'], points, distance


def segments(clip, track, owner):
    samples = (sample(f, track, owner) for f in clip)
    for (visible, reliable, far), batch in groupby(samples, key=lambda row: row[0]):
        rows = list(batch)
        points = [p for _, _, p, _ in rows if p is not None]
        gaps = [d for _, _, _, d in rows if d is not None]
        yield dict(frames=[rows[0][1], rows[-1][1]], visible=visible, reliable=reliable,
                   all_boxes_far=far if visible else None,
                   owner_points=[min(points), max(points)] if points else None,
                   gap_px=[round(min(gaps), 4), round(max(gaps), 4)] if gaps else None)


def explain(frames, events, obs):
    """Follow one geometry and episode. Source IDs are local to this one clip."""
    start, track, owner = obs['place_frame'], obs['track_id'], obs['place_hand_id']
    geometry = obs['geometry']
    place, = [e for e in events if e['geometry'] == geometry and e['event_id'] == obs['place_event_id']]
    related = [e for e in events if e['geometry'] == geometry and e['episode'] == place['episode']
               and e['hand_id'] == owner and e['track_id'] == track]
    summary = dict(geometry=geometry, place_frame=start, track_id=track, owner=owner,
                   owner_events=[[e['frame_id'], e['kind'], e['reason']] for e in related],
                   clearance=obs['status'])
    if obs['status'] == clearance.NONE:
        return dict(summary, reason=obs['reason'])

    first, last = obs['first_frame'], obs['last_frame']
    clip = [f for f in frames if start <= f['frame_id'] <= last]
    summary.update(window=[first, last], reliable_ids=obs['reliable_ids'],
                   place_to_window_end_ns=clip[-1]['t_ns'] - clip[0]['t_ns'],
                   segments=list(segments(clip, track, owner)))
    # Only compare geometry. A nearby box after a gap cannot establish identity.
    previous = next(f for f in reversed(clip) if f['frame_id'] < first and owner in clearance.hands(f)[0])
    window_start = next(f for f in clip if f['frame_id'] == first)
    before = clearance.hands(previous)[0][owner]
    after = clearance.hands(window_start)[0]
    summary['before_window'] = dict(
        last_owner_frame=previous['frame_id'], elapsed_ns=window_start['t_ns'] - previous['t_ns'],
        iou_by_reliable_id={hid: round(iou(before, after[hid]), 6) for hid in obs['reliable_ids']})
    return summary


def audit(root, mcap=False):
    manifest = verify(root)
    vision = root / 'vision'
    decision_path = root / 'task/decision.json'
    records = ros.timeline(vision, decision_path=decision_path)
    frames = list(ros.rows(vision / 'tracks.jsonl'))
    events = list(ros.rows(vision / 'events.jsonl'))
    check(len({(f['session'], f['generation']) for f in frames}) == 1,
          'expected one session and generation')
    result = read(root / 'clearance.json')
    check(clearance.analyze(frames, events) == {k: v for k, v in result.items() if k != 'input_sha256'},
          'clearance differs from recomputed observations')
    with tempfile.TemporaryDirectory() as tmp:
        decision = j11_replay.run(vision / 'tracks.jsonl', root / 'clearance.json', Path(tmp) / 'task')
    check(decision == read(decision_path), 'expected reproducible decision without task annotations')
    report = dict(schema=1, mode='OFFLINE_REPLAY', frames=len(frames), events=len(events),
                  inputs={k: manifest['files'][k] for k in
                          ('vision/tracks.jsonl', 'vision/events.jsonl', 'clearance.json', 'task/decision.json')},
                  task=manifest['task'], missing=decision['evidence']['missing'],
                  criteria=result['criteria'], events_by_geometry=dict(Counter(e['geometry'] for e in events)),
                  observations=[explain(frames, events, obs) for obs in result['observations']],
                  mcap=decode_bag(root, records) if mcap else None)
    if 'consumer.log' in manifest['files']:
        sdk = read(root / 'consumer.log')
        expected = dict(lines=len(frames), accepted=len(frames), malformed=0, rejected={},
                        hands=sum(len(f['hands']) for f in frames),
                        objects=sum(len(f['tracks']) for f in frames),
                        max_gap_ns=max((b['t_ns'] - a['t_ns'] for a, b in zip(frames, frames[1:])), default=0))
        check(all(type(sdk[k]) is type(v) and sdk[k] == v for k, v in expected.items()), 'consumer counts mismatch')
        report['consumer_log'] = expected
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--mcap', action='store_true', help='requires mcap and mcap-ros2-support')
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument('--out', type=Path)
    dest.add_argument('--check', type=Path)
    args = parser.parse_args()
    try:
        report = audit(args.run, args.mcap)
        if args.out:
            check(args.run.resolve() not in args.out.resolve().parents, 'write outside the frozen run')
            write(args.out, report)
        else:
            check(report == read(args.check), 'report mismatch')
        print(report['frames'], 'frames,', report['events'], 'events,', report['task']['status'])
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
