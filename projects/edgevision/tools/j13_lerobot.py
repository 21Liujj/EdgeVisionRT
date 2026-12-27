#!/usr/bin/env python3
"""Audit one local LeRobot v2.1 SO-101 episode. Requires pyarrow and PyAV."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def metadata(root, episode):
    meta = root / 'meta'
    info = json.loads((meta / 'info.json').read_text(encoding='utf-8'))
    check(info['codebase_version'] == 'v2.1' and info['robot_type'] == 'so101_follower', 'expected SO-101 v2.1')
    check(type(info['fps']) is int and info['fps'] > 0, 'bad fps')

    def index(name, key, count):
        rows = [json.loads(s) for s in (meta / name).read_text(encoding='utf-8').splitlines()]
        check(len(rows) == count and all(type(r[key]) is int and r[key] == i for i, r in enumerate(rows)),
              f'invalid {name} index or count')
        return rows

    clips = index('episodes.jsonl', 'episode_index', info['total_episodes'])
    tasks = index('tasks.jsonl', 'task_index', info['total_tasks'])
    check(0 <= episode < len(clips), 'episode out of range')
    check(all(type(e['length']) is int and e['length'] > 0 for e in clips) and
          sum(e['length'] for e in clips) == info['total_frames'], 'invalid episode lengths')
    selected = clips[episode]
    matches = [t for t in tasks if selected['tasks'] == [t['task']]]
    check(len(matches) == 1 and isinstance(matches[0]['task'], str) and matches[0]['task'].strip(),
          'expected one unambiguous task')
    offset = sum(e['length'] for e in clips[:episode])
    return info, selected['length'], matches[0], offset


def check_rows(rows, episode, offset, task_index, count, fps):
    check(len(rows) == count, 'Parquet length mismatch')
    errors = []
    for i, row in enumerate(rows):
        for field, value in [('episode_index', episode), ('task_index', task_index),
                             ('frame_index', i), ('index', offset + i)]:
            check(type(row[field]) is int and row[field] == value, f'row {i}: bad {field}')
        t = row['timestamp']
        check(type(t) in (float, int) and math.isfinite(t) and abs(t - i / fps) <= 1e-5,
              f'row {i}: bad timestamp')
        errors.append(abs(t - i / fps))
        for name in ('action', 'observation.state'):
            v = row[name]
            check(isinstance(v, list) and len(v) == 6 and
                  all(type(x) in (float, int) and math.isfinite(x) for x in v), f'row {i}: bad {name}')
    return max(errors)


def inspect_view(stream, decoded, feature, fps, rows):
    height, width, channels = feature['shape']
    check(feature['dtype'] == 'video' and channels == 3, 'expected color video')
    check(stream.average_rate == fps, 'container fps mismatch')
    for key in ('info', 'video_info'):
        if key in feature:
            meta = feature[key]
            check((meta['video.width'], meta['video.height'], meta['video.fps']) == (width, height, fps),
                  'video metadata mismatch')
    first = last = None
    worst = 0.0
    n = 0
    for i, picture in enumerate(decoded):
        check(i < len(rows), 'extra video frame')
        check((picture.width, picture.height) == (width, height) and not picture.is_corrupt,
              f'bad video frame {i}')
        pts = picture.pts
        check(pts is not None and picture.time_base == stream.time_base and
              (last is None or pts > last), f'invalid PTS at frame {i}')
        delta = abs(float(pts * stream.time_base) - rows[i]['timestamp'])
        check(delta <= 1e-5, f'video/Parquet time mismatch at frame {i}')
        if i == 0:
            first = pts
        last, worst, n = pts, max(worst, delta), i + 1
    check(n == len(rows), 'missing video frames')
    return dict(decoded_frames=n, width=width, height=height, fps=float(stream.average_rate),
                codec=stream.codec_context.name, time_base=str(stream.time_base),
                first_pts=first, last_pts=last, first_s=float(first * stream.time_base),
                last_s=float(last * stream.time_base), max_abs_pts_error_s=worst)


def audit(root, episode):
    import av
    import pyarrow
    import pyarrow.parquet as pq

    files = [root / 'meta' / p for p in ('info.json', 'episodes.jsonl', 'tasks.jsonl')]
    info, count, task, offset = metadata(root, episode)
    chunk = episode // info['chunks_size']
    key = f'episode_{episode:06d}'
    data = root / f'data/chunk-{chunk:03d}/{key}.parquet'
    files.append(data)
    for field in ('action', 'observation.state'):
        check(info['features'][field]['shape'] == [6], f'unexpected {field} shape')
    rows = pq.read_table(data).to_pylist()
    worst = check_rows(rows, episode, offset, task['task_index'], count, info['fps'])
    views = {}
    for camera in ('front', 'wrist'):
        name = 'observation.images.' + camera
        video = root / f'videos/chunk-{chunk:03d}' / name / f'{key}.mp4'
        files.append(video)
        with av.open(str(video)) as container:
            check(len(container.streams.video) == 1, 'expected one video stream')
            views[camera] = inspect_view(container.streams.video[0], container.decode(video=0),
                                         info['features'][name], info['fps'], rows)
    return dict(status='PASS', scope='LOCAL_EPISODE_CONTAINER_ALIGNMENT', hardware_sync_verified=False,
                task_success=None, dataset=root.name, version=info['codebase_version'], robot=info['robot_type'],
                episode=episode, frames=count, fps=info['fps'], action_dim=6, state_dim=6, **task,
                first_timestamp_s=rows[0]['timestamp'], last_timestamp_s=rows[-1]['timestamp'],
                max_abs_timestamp_error_s=worst, tolerance_s=1e-5, views=views,
                versions=dict(pyarrow=pyarrow.__version__, av=av.__version__),
                sha256={p.relative_to(root).as_posix(): sha(p) for p in files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--episode', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        check(not args.out.exists(), 'output already exists')
        report = audit(args.root, args.episode)
        with args.out.open('x', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write('\n')
        print(json.dumps(report, ensure_ascii=False))
    except (ImportError, OSError, ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
