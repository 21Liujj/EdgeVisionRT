"""Score frozen detections on one Primary box per annotated RoboInter frame."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from statistics import mean


CLASSES = {'cup': 41, 'bottle': 39, 'bowl': 45}
SOURCES = ('yolo', 'lk', 'template', 'drop')
FIELDS = ('run', 'episode_id', 'frame_id', 'source', 'age_us', 'best_iou', 'agnostic_iou')
LIMIT_US = 33333
NOTE = ('Primary frames only. Best IoU is measured independently in each frame. '
        'No identity, visibility, false-positive or task-success claims. '
        'Miss runs use adjacent source frames at IoU < 0.5. First hit waits start at '
        'the first annotated frame, with null for no hit. Macro averages weight episodes '
        'equally and omit null waits. age_us is service time only, excluding queue wait.')


def check(value, message):
    if not value:
        raise ValueError(message)


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), 'duplicate JSON key')
    return obj


def decode(raw):
    obj = json.loads(raw, object_pairs_hook=unique)
    check(isinstance(obj, dict), 'expected JSON object')
    return obj


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    check(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value), 'invalid digest')
    return value


def integer(n):
    check(type(n) is int and n >= 0, 'expected nonnegative integer')
    return n


def box(x, meta):
    check(isinstance(x, list) and len(x) == 4 and all(type(v) in (float, int) for v in x)
          and 0 <= x[0] < x[2] <= meta['width'] and 0 <= x[1] < x[3] <= meta['height'], 'invalid box')
    return x


def iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return min(1., intersection/union)


def load_source(folder):
    raw = (folder/'meta.json').read_bytes()
    labels = (folder/'boxes.jsonl').read_bytes()
    episodes, videos, truth = {}, {}, {}
    for e in decode(raw)['episodes']:
        eid, video = integer(e['episode_id']), digest(e['sha256'])
        check(eid not in episodes and video not in videos, 'duplicate episode or video')
        check(integer(e['frames']) and integer(e['width']) and integer(e['height']) and e['fps'] == 10,
              'invalid video geometry or timebase')
        check(CLASSES.get(e['category']) == integer(e['class_id']), 'episode category mismatch')
        episodes[eid], videos[video] = e, eid
    for line in labels.splitlines():
        r = decode(line)
        if r['quality'] != 'Primary':
            continue
        eid, f = integer(r['episode_id']), integer(r['frame_id'])
        check(eid in episodes and (eid, f) not in truth, 'unknown or duplicate Primary frame')
        e = episodes[eid]
        check(f < e['frames'] and r['category'] == e['category']
              and integer(r['class_id']) == e['class_id'], 'Primary frame mismatch')
        truth[eid, f] = box(r['box'], e)
    check(episodes and {k[0] for k in truth} == episodes.keys(), 'missing Primary annotations')
    info = dict(meta_sha256=sha(raw), boxes_sha256=sha(labels), episodes=len(episodes),
                frames=sum(e['frames'] for e in episodes.values()), primary_frames=len(truth))
    return episodes, videos, truth, info


def evaluate(folder, episodes, videos, truth):
    raw = (folder/'predictions.jsonl').read_bytes()
    meta = decode((folder/'summary.json').read_bytes())
    check(sha(raw) == meta['predictions_sha256'], 'predictions hash mismatch')
    seen, result = set(), {}
    for line in raw.splitlines():
        r = decode(line)
        eid = videos.get(r['video_sha256'])
        check(eid is not None, 'unknown video')
        e, f = episodes[eid], integer(r['frame_id'])
        key = eid, f
        check(f < e['frames'] and key not in seen, 'duplicate or out-of-range prediction')
        seen.add(key)
        src, age, boxes = r['source'], integer(r['age_us']), r['boxes']
        check(src in SOURCES and isinstance(boxes, list) and (src != 'drop' or not boxes), 'invalid source')
        same = any_class = 0.
        for item in boxes:
            check(isinstance(item, list) and len(item) == 5 and integer(item[0]) < 80, 'invalid detection')
            coords = box(item[1:], e)
            if key in truth:
                overlap = iou(truth[key], coords)
                any_class = max(any_class, overlap)
                if item[0] == e['class_id']:
                    same = max(same, overlap)
        if key in truth:
            result[key] = src, age, same, any_class
    check(len(seen) == sum(e['frames'] for e in episodes.values()), 'missing prediction frame')
    return result, digest(meta['engine_sha256']), meta['predictions_sha256']


def measure(values):
    hits = hits75 = timely = streak = longest = 0
    previous = first = None
    for frame, age, best in values:
        if best >= .5:
            if first is None:
                first = frame
            hits += 1
            hits75 += best >= .75
            timely += age <= LIMIT_US
            streak = 0
        else:
            streak = streak+1 if previous == frame-1 else 1
            longest = max(longest, streak)
        previous = frame
    n = len(values)
    return dict(hits50=hits, hits75=hits75, coverage50=hits/n, coverage75=hits75/n,
                mean_best_iou=mean(v[2] for v in values), on_time_correct=timely,
                on_time_coverage=timely/n, longest_miss_frames=longest,
                first_hit_wait_frames=first-values[0][0] if first is not None else None)


def summarize(records):
    grouped = defaultdict(list)
    for (eid, frame), item in sorted(records.items()):
        grouped[eid].append((frame, *item))
    episodes = {str(e): dict(frames=len(rows), sources=dict(Counter(r[1] for r in rows)))
                for e, rows in grouped.items()}
    n = len(records)
    total = dict(frames=n, sources=dict(Counter(r[0] for r in records.values())))
    macro = dict(episodes=len(episodes))
    for metric, index in [('same_class', 3), ('class_agnostic', 4)]:
        for eid, rows in grouped.items():
            episodes[str(eid)][metric] = measure([(r[0], r[2], r[index]) for r in rows])
        parts = [e[metric] for e in episodes.values()]
        pooled = {k: sum(p[k] for p in parts) for k in ('hits50', 'hits75', 'on_time_correct')}
        pooled.update(coverage50=pooled['hits50']/n, coverage75=pooled['hits75']/n,
                      on_time_coverage=pooled['on_time_correct']/n,
                      mean_best_iou=mean(r[index-1] for r in records.values()),
                      longest_miss_frames=max(p['longest_miss_frames'] for p in parts))
        total[metric] = pooled
        waits = [p['first_hit_wait_frames'] for p in parts if p['first_hit_wait_frames'] is not None]
        macro[metric] = {k: mean(p[k] for p in parts) for k in
                         ('coverage50', 'coverage75', 'on_time_coverage', 'mean_best_iou', 'longest_miss_frames')}
        macro[metric].update(first_hit_wait_frames=mean(waits) if waits else None,
                             episodes_with_hit=len(waits), episodes_without_hit=len(parts)-len(waits))
    return dict(total=total, macro=macro, episodes=episodes)


def run(source, runs, out):
    episodes, videos, truth, info = load_source(source)
    data, hashes, engine = {}, {}, None
    for spec in runs:
        name, _, path = spec.partition('=')
        check(re.fullmatch('[A-Za-z][A-Za-z0-9_-]{0,39}', name) and path.strip() and name not in data,
              'expected unique NAME=DIR')
        records, current, hashes[name] = evaluate(Path(path), episodes, videos, truth)
        check(engine is None or engine == current, 'engine mismatch')
        engine, data[name] = current, records
    check(data, 'no runs')
    report = dict(source=info, engine_sha256=engine, predictions_sha256=hashes,
                  service_limit_us=LIMIT_US, note=NOTE, runs={k: summarize(v) for k, v in data.items()})
    out.mkdir(parents=True, exist_ok=False)
    with (out/'frames.csv').open('x', encoding='utf8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(FIELDS)
        for name, records in data.items():
            for key, item in sorted(records.items()):
                writer.writerow((name, *key, *item))
    report['frames_sha256'] = sha((out/'frames.csv').read_bytes())
    with (out/'summary.json').open('x', encoding='utf8', newline='\n') as f:
        print(json.dumps(report, indent=2, allow_nan=False), file=f)
    return report


def verify(folder):
    """Recalculate metrics from released IoUs. Does not re-run inference or recompute boxes."""
    report = decode((folder/'summary.json').read_bytes())
    raw = (folder/'frames.csv').read_bytes()
    check(sha(raw) == report['frames_sha256'] and report['service_limit_us'] == LIMIT_US, 'CSV or limit drift')
    reader = csv.reader(io.StringIO(raw.decode('utf8')), strict=True)
    check(tuple(next(reader, ())) == FIELDS, 'CSV header')
    data = defaultdict(dict)
    for name, episode, frame, src, age, x, y in reader:
        key = integer(int(episode)), integer(int(frame))
        a, b = float(x), float(y)
        check(src in SOURCES and 0 <= a <= b <= 1 and (src != 'drop' or b == 0), 'invalid CSV evidence')
        check(key not in data[name], 'duplicate CSV frame')
        data[name][key] = src, integer(int(age)), a, b
    check(data and data.keys() == report['runs'].keys() == report['predictions_sha256'].keys(), 'run mismatch')
    reference = next(iter(data.values())).keys()
    check(len(reference) == report['source']['primary_frames']
          and len({k[0] for k in reference}) == report['source']['episodes'], 'coverage mismatch')
    for name, records in data.items():
        check(records.keys() == reference and summarize(records) == report['runs'][name], 'metric mismatch')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--run', action='append', metavar='NAME=DIR')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--verify', type=Path, metavar='REPORT_DIR')
    args = parser.parse_args()
    if args.verify and not any((args.source, args.run, args.out)):
        result = verify(args.verify)
    elif not args.verify and all((args.source, args.run, args.out)):
        result = run(args.source, args.run, args.out)
    else:
        parser.error('use --source DIR --run NAME=DIR [--run ...] --out NEWDIR or --verify REPORT_DIR')
    print(json.dumps({key: value['total'] for key, value in result['runs'].items()}))
