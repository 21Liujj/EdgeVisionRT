#!/usr/bin/env python3
"""Adapt admitted J05/J11 logs to typed replay messages. 'check' needs only Python."""
import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

TYPES = {'perception': 'PerceptionResult', 'events': 'InteractionEvent', 'decision': 'TaskDecision'}
PREFIX = '/edgevision/replay/'
MAX_ID = 2**63 - 1
REPLAY = dict(schema_version=1, is_replay=True)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def uint(x, low=0, high=2**64 - 1):
    require(type(x) is int and low <= x <= high, f'invalid integer {x!r}')
    return x


def number(x):
    require(type(x) in (int, float) and math.isfinite(x), f'invalid number {x!r}')
    return float(x)


def boolean(x):
    require(type(x) is bool, 'expected a boolean')
    return x


def text(x, limit=None):
    require(isinstance(x, str) and x and '\0' not in x, 'expected non-empty text')
    require(not limit or len(x.encode()) <= limit, 'text too long')
    return x


def vector(xs, n):
    require(isinstance(xs, list) and len(xs) == n, f'expected {n} elements')
    return xs


def box(row):
    b = list(map(number, vector(row['box'], 4)))
    require(b[2] > b[0] and b[3] > b[1], 'empty box')
    return b


def score(x):
    if x is None:
        return 0.0  # Only read in combination with has_score / has_det_score.
    s = number(x)
    require(0 <= s <= 1, 'invalid score')
    return s


def encode(obj):
    require(isinstance(obj, dict), 'expected JSON object')
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':'))


def hand(h):
    pts = [list(map(number, vector(p, 3))) for p in vector(h['keypoints'], 21)]
    return dict(hand_id=text(h['hand_id'], 16), box_px=box(h),
                has_det_score=h.get('det_score') is not None, det_score=score(h.get('det_score')),
                keypoints_xy_px=[v for p in pts for v in p[:2]], keypoint_scores=[p[2] for p in pts],
                keypoint_valid=list(map(boolean, vector(h['valid'], 21))))


def tracked(o, w, h):
    mask = o.get('mask')
    if mask is not None:
        require(list(map(uint, vector(mask['size'], 2))) == [h, w], 'mask size mismatch')
    require(o['identity'] in ('known', 'unknown'), 'bad identity')
    return dict(track_id=uint(o['track_id'], 1, MAX_ID), class_id=uint(o['class_id'], 0, 1000000),
                box_px=box(o), anchor_px=list(map(number, vector(o['anchor_px'], 2))),
                visible=boolean(o['visible']), confirmed=boolean(o['confirmed']),
                conflicted=boolean(o['conflicted']), identity_known=o['identity'] == 'known',
                has_score=o.get('score') is not None, score=score(o.get('score')),
                mask_rle='' if mask is None else text(mask['counts']))


def check_time(seconds, ns):
    # J05 t_s is rounded to microseconds. The frame's integer stamp is authoritative.
    require(abs(number(seconds) * 1e9 - ns) <= 1000, 'source time mismatch')


def perception(row):
    w, h = [uint(n, 1, 16384) for n in vector(row['size'], 2)]
    for name, limit in [('hands', 4), ('tracks', 100)]:
        require(isinstance(row[name], list) and len(row[name]) <= limit, f'invalid {name}')
    ns = uint(row['t_ns'])
    if 't_s' in row:
        check_time(row['t_s'], ns)
    return dict(**REPLAY, session=text(row['session'], 64), generation=uint(row['generation']),
                frame_id=uint(row['frame_id']), t_ns=ns, width=w, height=h,
                hands=[hand(hd) for hd in row['hands']],
                objects=[tracked(obj, w, h) for obj in row['tracks']])


def event(row, frames, transitions):
    session, gen, owner, ep, kind, seq = text(row['event_id']).rsplit('/', 5)
    require(gen.isdecimal() and seq.isdecimal() and ep == str(uint(row['episode']))
            and owner == row['hand_id'] and kind == row['kind'], 'event identity mismatch')
    key = (session, uint(int(gen)), uint(row['frame_id']))
    if row['reason'] == 'SESSION_CHANGED':
        # J05 aborts the old episode on the first admitted frame of the new stream.
        trigger = transitions.get(key[:2])
        require(kind == 'UNKNOWN' and trigger and trigger[2] == key[2], 'invalid session boundary')
        key = trigger
    require(key in frames, f'no matching frame for {key}')
    ns = frames[key]['t_ns']
    check_time(row['t_s'], ns)
    require(row['geometry'] in ('box', 'mask'), 'unexpected geometry')
    tid = row['track_id']
    if tid is not None and not (type(tid) is int and tid == -1):
        uint(tid, 1, MAX_ID)
    require(isinstance(row['candidates'], list), 'invalid candidates')
    return key, dict(**REPLAY, session=key[0], generation=key[1], frame_id=key[2], t_ns=ns,
                     geometry=row['geometry'], event_id=row['event_id'], kind=text(kind),
                     episode=row['episode'], hand_id=text(owner, 16), has_track_id=tid not in (None, -1),
                     track_id=tid if tid is not None else -1,
                     candidates=[uint(x, 1, MAX_ID) for x in row['candidates']],
                     reason='' if row['reason'] is None else text(row['reason']),
                     evidence_json=encode(row['evidence']))


def decision(row, frames, events):
    e = row.get('evidence', {})
    encoded = encode(e)
    require(row['status'] in ('UNKNOWN', 'COMPLETED', 'NOT_COMPLETED', 'CANCELLED'), 'bad decision')
    stream = 'session' in e
    require(stream == ('generation' in e), 'incomplete decision identity')
    session = text(e['session'], 64) if stream else ''
    gen = uint(e.get('generation', 0))
    if stream:
        require(any(k[:2] == (session, gen) for k in frames), 'decision stream mismatch')
    last = uint(e.get('last_frame', 0))
    ns = 0
    if 'last_frame' in e:
        ns = frames[(session, gen, last)]['t_ns']
    if 'place_event_id' in e:
        place = events[(e['geometry'], e['place_event_id'])]
        require(place['kind'] == 'PLACE' and (not stream or
                (place['session'], place['generation']) == (session, gen)), 'bad PLACE reference')
    return dict(**REPLAY, status=row['status'], reason=text(row['reason']), has_stream=stream,
                session=session, generation=gen, has_last_frame='last_frame' in e,
                last_frame=last, last_frame_t_ns=ns, has_target='target_id' in e,
                target_id=uint(e['target_id'], 1, MAX_ID) if 'target_id' in e else 0,
                evidence_json=encoded, input_sha256_json=encode(row.get('input_sha256', {})))


def rows(path):
    with path.open(encoding='utf-8') as source:
        for line in source:
            yield json.loads(line)


def timeline(run, events_path=None, decision_path=None):
    frames, retired, previous, transitions = {}, set(), None, {}
    for raw in rows(run / 'tracks.jsonl'):
        frame = perception(raw)
        s, g, i = key = (frame['session'], frame['generation'], frame['frame_id'])
        require(s not in retired, 'retired session')
        if previous:
            if previous[:2] != key[:2]:
                transitions[previous[:2]] = key
            if s != previous[0]:
                retired.add(previous[0])
            else:
                require(g >= previous[1], 'stale generation')
                if g == previous[1]:
                    require(i > previous[2] and frame['t_ns'] > frames[previous]['t_ns'],
                            'late or duplicate frame')
        frames[key], previous = frame, key
    require(frames, 'no admitted frames')
    grouped, events = defaultdict(list), {}
    for raw in rows(events_path or run / 'events.jsonl'):
        key, ev = event(raw, frames, transitions)
        identity = (ev['geometry'], ev['event_id'])
        require(identity not in events, f'duplicate event {identity}')
        events[identity] = ev
        grouped[key].append(ev)

    # Bag time is synthetic, strictly ordered, starts at 1 s. Keep source t_ns unchanged.
    records, previous, stamp = [], None, 999999999
    for key, frame in frames.items():
        if previous != key[:2]:
            offset = stamp + 1 - frame['t_ns']
            previous = key[:2]
        stamp = max(stamp + 1, offset + frame['t_ns'])
        records.append((stamp, 'perception', frame))
        for ev in grouped[key]:
            stamp += 1
            records.append((stamp, 'events', ev))
    if decision_path:
        report = json.loads(decision_path.read_text(encoding='utf-8'))
        records.append((stamp + 1, 'decision', decision(report, frames, events)))
    require(records[-1][0] <= MAX_ID, 'bag time overflow')
    return records


def message(topic, fields):
    from edgevision_interfaces import msg
    if topic == 'perception':
        fields = dict(fields, hands=[msg.HandResult(**h) for h in fields['hands']],
                      objects=[msg.ObjectResult(**o) for o in fields['objects']])
    out = getattr(msg, TYPES[topic])(**fields)
    out.header.frame_id = 'camera_optical_frame' if topic != 'decision' else ''
    return out


def match(actual, expected, path):
    # Fixed arrays can be numpy arrays in Humble. Compare their elements, not CDR padding.
    if isinstance(expected, dict):
        for k, v in expected.items():
            match(getattr(actual, k), v, f'{path}.{k}')
    elif isinstance(expected, list):
        require(len(actual) == len(expected), f'{path} length differs')
        for i, v in enumerate(expected):
            match(actual[i], v, f'{path}[{i}]')
    else:
        require(actual == expected, f'{path} value differs')


def bag_io(args, records, topics):
    import rosbag2_py as bag
    from edgevision_interfaces import msg
    from rclpy.serialization import deserialize_message, serialize_message

    storage = bag.StorageOptions(uri=str(args.bag), storage_id=args.storage)
    converter = bag.ConverterOptions('', '')
    names = {PREFIX + k: 'edgevision_interfaces/msg/' + TYPES[k] for k in topics}
    if args.mode == 'record':
        require(not args.bag.exists(), f'output already exists: {args.bag}')
        writer = bag.SequentialWriter()
        writer.open(storage, converter)
        try:
            for name, ros_type in names.items():
                writer.create_topic(bag.TopicMetadata(name=name, type=ros_type, serialization_format='cdr'))
            for stamp, topic, fields in records:
                writer.write(PREFIX + topic, serialize_message(message(topic, fields)), stamp)
        finally:
            del writer  # Humble finalizes metadata on destruction.
        return

    reader = bag.SequentialReader()
    reader.open(storage, converter)
    metadata = reader.get_all_topics_and_types()
    require({t.name: t.type for t in metadata} == names and
            all(t.serialization_format == 'cdr' for t in metadata), 'wrong bag topics or encoding')
    for i, (stamp, topic, fields) in enumerate(records):
        require(reader.has_next(), f'missing record {i}')
        name, payload, timestamp = reader.read_next()
        require((name, timestamp) == (PREFIX + topic, stamp), f'wrong topic or time at {i}')
        actual = deserialize_message(payload, getattr(msg, TYPES[topic]))
        header = dict(frame_id='camera_optical_frame' if topic != 'decision' else '',
                      stamp=dict(sec=0, nanosec=0))
        match(actual, dict(fields, header=header), f'{name}[{i}]')
    require(not reader.has_next(), 'unexpected trailing records')


def publish(records, topics, rate):
    import rclpy
    from edgevision_interfaces import msg
    from rclpy.qos import QoSProfile, ReliabilityPolicy

    require(math.isfinite(rate) and rate > 0, 'rate must be finite and positive')
    rclpy.init(args=[])
    node = rclpy.create_node('edgevision_replay')
    try:
        pubs = {}
        for k in topics:
            qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT) if k == 'perception' else 10
            pubs[k] = node.create_publisher(getattr(msg, TYPES[k]), PREFIX + k, qos)
        start = time.monotonic() + 0.5
        for stamp, topic, fields in records:
            out = message(topic, fields)
            due = start + (stamp - records[0][0]) / 1e9 / rate
            time.sleep(max(0, due - time.monotonic()))
            out.header.stamp = node.get_clock().now().to_msg()
            pubs[topic].publish(out)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    for mode in ('check', 'record', 'verify', 'publish'):
        sub = modes.add_parser(mode)
        sub.add_argument('--run', required=True, type=Path, help='J05 directory with tracks.jsonl and events.jsonl')
        sub.add_argument('--events', type=Path, help='override events.jsonl')
        sub.add_argument('--decision', type=Path, help='optional J11 report')
        if mode in ('record', 'verify'):
            sub.add_argument('--bag', type=Path, required=True)
            sub.add_argument('--storage', choices=('mcap', 'sqlite3'), default='mcap')
        if mode == 'publish':
            sub.add_argument('--rate', type=float, default=1.0)
    args = parser.parse_args()
    try:
        records = timeline(args.run, args.events, args.decision)
        counts = Counter(topic for _, topic, _ in records)
        report = dict(mode=args.mode, is_replay=True, counts=counts, total=len(records))
        if args.mode in ('record', 'verify'):
            bag_io(args, records, counts)
            report.update(storage=args.storage, bag=str(args.bag))
        elif args.mode == 'publish':
            publish(records, counts, args.rate)
        print(encode(report))
    except (AssertionError, OSError, ValueError, OverflowError, KeyError, TypeError, ImportError, RuntimeError) as exc:
        parser.error(f'{type(exc).__name__}: {exc}')


if __name__ == '__main__':
    main()
