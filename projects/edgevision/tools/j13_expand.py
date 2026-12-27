"""Freeze the DROID validation extension before inference. No reward-dependent sampling."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
import urllib.request

import j13_roboreward as rr


def plan(raw, catalog):
    index = rr.expansion_index(raw)
    groups = {s['source_group'] for s in index if not s['seen_in_pilot']}
    matched = sorted(i for s in index if s['source_group'] in groups for i in s['matching_rows'])
    siblings = [i for i, line in enumerate(raw.splitlines())
                if (m := rr.PATTERN.fullmatch(json.loads(line)['file_name'])) and m[1] in groups]
    selected = rr.samples(raw, siblings)
    seen = {catalog[r['file_name']] for r in rr.samples(raw, rr.PILOT)}
    videos = [catalog[r['file_name']] for r in selected]
    rr.require(not seen.intersection(videos), 'pilot media overlap')
    rr.require(not set(rr.PILOT).intersection(siblings), 'pilot row overlap')
    rr.require(len(groups) == 28 and len(matched) == 71 and len(siblings) == 130,
               'frozen selection changed')
    return dict(revision=rr.VERSION, metadata_sha256=rr.sha(raw), split='val', pilot_rows=rr.PILOT,
                source_groups=sorted(groups,key=int), matching_rows=matched, all_rows=siblings,
                unique_videos=len(set(videos)), views=['last','six'], order='sample_id',
                paired_unit='source trajectory', primary='absolute error on jointly rated rows',
                secondary=['coverage','false fives','within-source instruction ranking','progress ranking'])


def acquire(root, row, expected):
    name = row['file_name']
    dst = root/('rr%05d.mp4' % row['row'])
    if dst.exists():
        rr.require(rr.sha(dst.read_bytes()) == expected, 'incorrect cached video')
        return
    for attempt in range(3):
        try:
            with urllib.request.urlopen(rr.BASE+name, timeout=45) as stream:
                data = stream.read(32*1024*1024+1)
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    rr.require(rr.sha(data) == expected and data[4:8] == b'ftyp', 'bad video')
    with dst.open('xb') as f:
        f.write(data)


def main(root, label, fetch):
    rr.require(label.isascii() and label.isalnum(), 'use an alphanumeric label')
    root.mkdir(exist_ok=True,parents=True)
    raw = rr.read_or_fetch(root/'rr-val.jsonl','metadata.jsonl',fetch)
    tree = root/'expanded'/'droid-tree.json'
    if fetch and not tree.exists():
        tree.parent.mkdir(exist_ok=True)
        url = f'https://huggingface.co/api/datasets/teetone/RoboReward/tree/{rr.VERSION}/val/droid?limit=1000'
        with urllib.request.urlopen(url,timeout=45) as source:
            data = source.read()
        with tree.open('xb') as f:
            f.write(data)
    catalog = {v['path'][4:]: v['lfs']['oid'] for v in json.loads(tree.read_bytes())}
    selection = plan(raw, catalog)
    if fetch:
        rows = rr.samples(raw, selection['all_rows'])
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda x: acquire(root, x, catalog[x['file_name']]), rows))
    selection['catalog_sha256'] = rr.sha(tree.read_bytes())
    with (root/(label+'-plan.json')).open('x') as f:
        json.dump(selection,f,indent=2)
    for layout in selection['views']:
        output = root/(layout+'-'+label)
        report = rr.prepare(root,output,selection['all_rows'],layout,catalog=catalog)
        evidence = list(map(json.loads,(output/'source.jsonl').read_bytes().splitlines()))
        report['gap_rows'] = [r['row'] for r in evidence if r['penultimate_gap']]
        report['displayed_count_deficit'] = dict(Counter(r['declared_frames']-r['frames'] for r in evidence))
        print(json.dumps(report),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--label',default='d28')
    parser.add_argument('--fetch',action='store_true')
    args = parser.parse_args()
    main(args.root,args.label,args.fetch)
