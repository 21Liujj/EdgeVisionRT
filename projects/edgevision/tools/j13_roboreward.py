"""Create blind, offline DROID/RoboReward validation pilots. Keep labels off the inference host."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import urllib.request

VERSION = '469b9af76e8539e8d2ac553b081307738fd92ca5'
BASE = f'https://huggingface.co/datasets/teetone/RoboReward/resolve/{VERSION}/val/'
META = '73710f1ad522050b46e0b7f6e0ca35d6e7c0c61221b20f3f239b2dee878fdaec'
PILOT = [2194, 2211, 2222, 2231, 2369, 2370, 2371, 2372, 2373]
PATTERN = re.compile(r'droid/droid_originalsplit_train_index_([0-9]+)(?:_[a-z0-9_]+)?\.mp4')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_or_fetch(file, name, fetch):
    if fetch and not file.exists():
        with urllib.request.urlopen(BASE+name, timeout=60) as stream:
            content = stream.read(32*1024*1024+1)
        require(0 < len(content) <= 32*1024*1024, 'empty or oversized download')
        if name == 'metadata.jsonl':
            require(sha(content) == META, 'wrong metadata version')
        else:
            require(content[4:8] == b'ftyp', 'expected MP4')
        with file.open('xb') as f:
            f.write(content)
    return file.read_bytes()


def samples(raw, indices):
    require(sha(raw) == META, 'wrong validation metadata')
    records = raw.splitlines()
    require(indices and len(indices) == len(set(indices)), 'empty or duplicate indices')
    selected = []
    for i in indices:
        require(type(i) is int and 0 <= i < len(records), 'bad row index')
        row = json.loads(records[i])
        match = PATTERN.fullmatch(row['file_name'])
        require(match and type(row['reward']) is int and 1 <= row['reward'] <= 5
                and isinstance(row['task'], str) and 0 < len(row['task'].strip()) <= 1024, 'invalid DROID row')
        selected.append(dict(row=i, group=match[1], sample_id=sha(f'{VERSION}/val/{i}'.encode())[:16],
                             task=row['task'], reward=row['reward'], file_name=row['file_name']))
    return sorted(selected, key=lambda x: x['sample_id'])


def choose(n, layout):
    require(type(n) is int and n >= 6 and layout in ('six', 'last', 'repeat'), 'invalid episode or layout')
    if layout == 'repeat':
        return [n-1]*6
    return [n-1] if layout == 'last' else [round(i*(n-1)/5) for i in range(6)]


def expansion_index(raw):
    """Enumerate sibling rows before any future split. Never rank or filter by reward."""
    pilot = {r['group'] for r in samples(raw, PILOT)}
    pattern = re.compile(r'\b(cup|bottle|mug)\b', re.IGNORECASE)
    groups = {}
    for i, line in enumerate(raw.splitlines()):
        row = json.loads(line)
        match = PATTERN.fullmatch(row['file_name'])
        if match and pattern.search(row['task']):
            groups.setdefault(match[1], []).append(i)
    return [dict(source_group=g, seen_in_pilot=g in pilot, matching_rows=groups[g])
            for g in sorted(groups, key=int)]


def time_step(i, tick, n, declared, allow_tail_gap):
    """Never synthesize frames. Flag the verified single gap before the final displayed sample."""
    if abs(tick-i) < 0.01:
        return 0
    require(allow_tail_gap and i == n-1 and declared == n+1 and abs(tick-n) < 0.01,
            'gaps in displayed timeline')
    return 1


def render(data, layout, *, allow_tail_gap=False):
    import av
    from PIL import Image, ImageOps
    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.video[0]
        declared = stream.frames
        require(6 <= declared <= 18000 and stream.average_rate, 'frame count or rate')
        n = sum(1 for frame in container.decode(video=0))
        # Some edited validation clips have a final coded sample with no displayed frame.
        require(declared - n in (0, 1), 'unexpected number of displayed frames')
    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.video[0]
        indices = choose(n, layout)
        sizes = (768, 384) if layout == 'last' else (256, 192)
        canvas = Image.new('RGB', (768, 384))
        times, count, prev, tail_gap = [], 0, None, 0
        for i, frame in enumerate(container.decode(video=0)):
            count += 1
            require(frame.pts is not None and (prev is None or frame.pts > prev), 'invalid presentation order')
            tail_gap += time_step(i, float(frame.pts * frame.time_base * stream.average_rate),
                                  n, declared, allow_tail_gap)
            prev = frame.pts
            if i in indices:
                image = ImageOps.pad(frame.to_image().convert('RGB'), sizes, color='black')
                for ix, target in enumerate(indices):
                    if target == i:
                        canvas.paste(image, ((ix%3)*256, (ix//3)*192))
                        times.append(round(float(frame.pts * frame.time_base), 5))
        require(count == n and len(times) == len(indices), 'incomplete decode')
        output = io.BytesIO()
        canvas.save(output, format='JPEG', quality=90, optimize=True)
        return output.getvalue(), dict(frames=n, declared_frames=declared,
                                      fps=float(stream.average_rate), indices=indices, pts_s=times,
                                      penultimate_gap=bool(tail_gap))


def rows(path, records):
    with path.open('x', encoding='utf8') as out:
        for record in records:
            out.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')


def prepare(root, out, indices, layout, fetch=False, *, catalog=None):
    root.mkdir(parents=True, exist_ok=True)
    data = read_or_fetch(root/'rr-val.jsonl', 'metadata.jsonl', fetch)
    selected = samples(data, indices)
    out.mkdir(parents=True, exist_ok=False)
    blind = out/'blind'
    blind.mkdir()
    inputs, labels, cache = [], [], {}
    for item in selected:
        data = read_or_fetch(root/('rr%05d.mp4' % item['row']), item['file_name'], fetch)
        video_sha = sha(data)
        if catalog is None:
            image, evidence = render(data, layout)
        else:
            require(catalog.get(item['file_name']) == video_sha, 'video does not match frozen LFS digest')
            if video_sha not in cache:
                cache[video_sha] = render(data, layout, allow_tail_gap=True)
            image, evidence = cache[video_sha]
        key, sid = sha(image), item['sample_id']
        path = blind/(key+'.jpg')
        if not path.exists():
            path.write_bytes(image)
        item.update(video_sha256=video_sha, image_sha256=key, **evidence)
        # Control and six-frame input share an identical prompt and tile geometry.
        inputs.append(dict(sample_id=sid, task=item['task'], image_sha256=key,
                           layout='six' if layout == 'repeat' else layout))
        labels.append(dict(sample_id=sid, reward=item['reward']))
    rows(out/'source.jsonl', selected)
    rows(out/'reference.jsonl', labels)
    rows(blind/'inputs.jsonl', inputs)
    summary = dict(dataset='teetone/RoboReward', revision=VERSION, split='val', subset='DROID',
                   license='CC-BY-4.0', layout=layout, samples=len(selected),
                   groups=len(set(x['group'] for x in selected)),
                   videos=len(set(x['video_sha256'] for x in selected)), metadata_sha256=META)
    (out/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--rows', type=int, nargs='+', default=PILOT)
    parser.add_argument('--layout', choices=('six','last','repeat'), default='six')
    parser.add_argument('--fetch', action='store_true', help='download missing official validation files')
    parser.add_argument('--index', action='store_true', help='write DROID cup/bottle group index only')
    a = parser.parse_args()
    if a.index:
        rows(a.out, expansion_index((a.root/'rr-val.jsonl').read_bytes()))
    else:
        print(json.dumps(prepare(a.root, a.out, a.rows, a.layout, a.fetch)))
