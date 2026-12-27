"""Link frozen DROID ratings to class presence on the corresponding final JPEG."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
LABELS = ('cup', 'bottle')
KEYS = 'val_row group video_digest16 jpeg_digest16 reference last six'.split()
HASHES = {'ratings.csv': '2c1f6089ed3173792b5ef3b95a6952ea69b82ec63126ee6e038352040b0462a2',
          'ptq/droid.csv': '2163eca60cc15e21d18800b7b58152415c2a13cd00dab6a5238e87a0d7d9a78b'}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    raw = (ROOT / name).read_bytes()
    check(hashlib.sha256(raw).hexdigest() == HASHES[name], f'source changed: {name}')
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8'))))


def join(ratings, detections):
    tasks, videos, images = {}, {}, {}
    for row in ratings:
        uid, video, group = row['val_row'], row['video_digest16'], row['group']
        check(uid.isdecimal() and uid not in tasks, f'invalid or repeated task {uid}')
        check(re.fullmatch('[a-f0-9]{16}', video), 'bad video digest')
        check(group and videos.setdefault(video, group) == group, 'video spans source groups')
        tasks[uid] = row
    check((len(tasks), len(videos), len(set(videos.values()))) == (130, 77, 28), 'unexpected split')

    for row in detections:
        jpg, label = row['jpeg_digest16'], row['label']
        check(re.fullmatch('[a-f0-9]{16}', jpg) and label in LABELS, 'bad JPEG digest or class')
        keys = row['val_rows'].split()
        check(keys and len(set(keys)) == len(keys) and all(k in tasks for k in keys), 'invalid val_rows')
        image = images.setdefault(jpg, {'tasks': set(keys)})
        check(image['tasks'] == set(keys) and label not in image, 'duplicate or mismatched class rows')
        counts = (int(row['fp16_boxes']), int(row['mixed_boxes']))
        check(min(counts) >= 0, 'negative box count')
        image[label] = tuple(int(c > 0) for c in counts)

    by_task, by_video = {}, {}
    for jpg, image in images.items():
        check(all(k in image for k in LABELS), 'missing class')
        keys = image['tasks']
        sources = {tasks[k]['video_digest16'] for k in keys}
        check(len(sources) == 1, 'JPEG merges distinct videos')
        video = sources.pop()
        check(video not in by_video, 'video split across JPEGs')
        by_video[video] = jpg
        for k in keys:
            check(k not in by_task, f'multiple JPEGs for task {k}')
            by_task[k] = jpg
    check(by_task.keys() == tasks.keys(), 'incomplete task coverage')

    result = []
    for uid in sorted(tasks, key=int):
        jpg = by_task[uid]
        row = {k: tasks[uid][k] if k != 'jpeg_digest16' else jpg for k in KEYS}
        for label in LABELS:
            a, b = images[jpg][label]
            row[label + '_fp16'], row[label + '_mixed'], row[label + '_flip'] = a, b, int(a != b)
        result.append(row)
    return result


def summary(rows):
    affected = [r for r in rows if any(r[k + '_flip'] for k in LABELS)]
    for name, part in [('all', rows), ('flipped', affected)]:
        print(name, 'groups', len({r['group'] for r in part}),
              'videos', len({r['video_digest16'] for r in part}), 'tasks', len(part))
    for label in LABELS:
        per_image = {r['jpeg_digest16']: r for r in affected if r[label + '_flip']}
        print(label, 'fp16_only', sum(r[label + '_fp16'] for r in per_image.values()),
              'mixed_only', sum(r[label + '_mixed'] for r in per_image.values()))
    for key in ('last', 'six'):
        answers = [r for r in affected if r[key] != 'UNKNOWN']
        print(key, 'answered', len(answers), 'exact', sum(r[key] == r['reference'] for r in answers))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='create paired-tasks.csv only if absent')
    args = parser.parse_args()
    rows = join(read('ratings.csv'), read('ptq/droid.csv'))
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    raw = output.getvalue().encode()
    path = ROOT / 'paired-tasks.csv'
    if args.write:
        with path.open('xb') as stream:
            stream.write(raw)
    check(path.read_bytes() == raw, 'paired-tasks.csv differs from source tables')
    summary(rows)


if __name__ == '__main__':
    main()
