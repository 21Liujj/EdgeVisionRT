"""Record and verify one offline J13 MCAP. No live topics, camera, or actuator."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ros2/edgevision_replay/scripts'))
import j07_replay as replay


TOPICS = ('perception', 'decision')
REASON = 'OFFLINE_PROGRESS_SCORE_CANNOT_CONFIRM_EXECUTION'
DECISION_KEYS = {'session', 'sample_id', 'last_frame', 'last_frame_t_ns', 'prediction',
                 'tracks_used', 'image_sha256', 'tracks_sha256'}
require = replay.require


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def unique(items):
    obj = dict(items)
    require(len(obj) == len(items), 'duplicate JSON field')
    return obj


def rows(path):
    with path.open(encoding='utf-8') as src:
        for i, line in enumerate(src, 1):
            row = json.loads(line, object_pairs_hook=unique)
            require(isinstance(row, dict), f'{path.name}:{i}: expected object')
            yield row


def sha_key(value):
    require(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value), 'invalid SHA-256')
    return value


def read_decisions(path, tracks_sha):
    grouped, samples = defaultdict(list), set()
    for row in rows(path):
        require(set(row) == DECISION_KEYS, 'unexpected decision fields')
        session = sha_key(row['session'])
        sid = replay.text(row['sample_id'])
        require(sid not in samples, f'duplicate sample_id {sid}')
        samples.add(sid)
        if row['prediction'] != 'UNKNOWN':
            replay.uint(row['prediction'], 1, 5)
        for k in ('last_frame', 'last_frame_t_ns', 'tracks_used'):
            replay.uint(row[k])
        sha_key(row['image_sha256'])
        require(sha_key(row['tracks_sha256']) == tracks_sha, f'{sid}: tracks digest mismatch')
        grouped[session].append(row)
    require(samples, 'no decisions')
    return grouped


def decision(row, frame):
    sid, session = row['sample_id'], row['session']
    require(row['last_frame'] == frame['frame_id'] and row['last_frame_t_ns'] == frame['t_ns'],
            f'{sid}: not bound to final source frame')
    report = dict(status='UNKNOWN', reason=REASON, evidence=dict(row, generation=1),
                  input_sha256=dict(video=session, image=row['image_sha256'], tracks=row['tracks_sha256']))
    return replay.decision(report, {(session, 1, frame['frame_id']): frame}, {})


def timeline(tracks, grouped):
    """Keep source nanoseconds in each message. Only bag timestamps span videos."""
    seen = set()
    stamp = 999_999_999
    previous = None
    for raw in rows(tracks):
        frame = replay.perception(raw)
        session = sha_key(frame['session'])
        require(frame['generation'] == 1, f'{session}: unexpected generation')
        if previous is None or previous['session'] != session:
            if previous is not None:
                for row in grouped[previous['session']]:
                    stamp += 1
                    yield stamp, 'decision', decision(row, previous)
            require(session in grouped and session not in seen, f'{session}: missing decision or reopened stream')
            require(frame['frame_id'] == 0, f'{session}: missing first frame')
            seen.add(session)
            offset = stamp + 1 - frame['t_ns']
        else:
            require(frame['frame_id'] == previous['frame_id'] + 1 and frame['t_ns'] > previous['t_ns'],
                    f'{session}: missing, duplicate or unordered frame')
        stamp = offset + frame['t_ns']
        yield stamp, 'perception', frame
        previous = frame
    require(previous is not None and seen == set(grouped), 'missing video or unmatched decision')
    for row in grouped[previous['session']]:
        stamp += 1
        yield stamp, 'decision', decision(row, previous)
    require(stamp <= replay.MAX_ID, 'bag timestamp overflow')


def run(tracks, decisions, out):
    require(not out.exists(), f'output already exists: {out}')
    hashes = dict(tracks=digest(tracks), decisions=digest(decisions))
    grouped = read_decisions(decisions, hashes['tracks'])
    # Preflight before creating a bag. Stream each pass to bound memory even with RLE masks.
    counts = Counter()
    for stamp, topic, fields in timeline(tracks, grouped):
        counts[topic] += 1
    for mode in ('record', 'verify'):
        args = argparse.Namespace(mode=mode, bag=out, storage='mcap')
        replay.bag_io(args, timeline(tracks, grouped), TOPICS)
        require(hashes == dict(tracks=digest(tracks), decisions=digest(decisions)), 'input changed')
    report = dict(status='VERIFIED', storage='mcap', is_replay=True, sessions=len(grouped),
                  counts=dict(counts), total=sum(counts.values()), topics=[replay.PREFIX+t for t in TOPICS],
                  first_bag_ns=1_000_000_000, last_bag_ns=stamp, bag_time='synthetic',
                  decision_status='UNKNOWN', reason=REASON, input_sha256=hashes)
    with (out / 'verify.json').open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('tracks', 'decisions', 'out'):
        parser.add_argument('--' + arg, type=Path, required=True)
    cli = parser.parse_args()
    try:
        print(replay.encode(run(**vars(cli))))
    except (AssertionError, OSError, ValueError, OverflowError, KeyError, TypeError, ImportError, RuntimeError) as exc:
        parser.error(f'{type(exc).__name__}: {exc}')
