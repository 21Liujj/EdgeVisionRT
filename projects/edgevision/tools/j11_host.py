"""Rebuild the frozen DROID six-panel bundle, or score a strictly blind host run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request

import j10_host
import j11_completion_audit as audit
import j13_expand as expand
import j13_flow_score as flow
import j13_ratings as ratings
import j13_roboreward as rr
from j13_roboreward import require, sha

TREE = f'https://huggingface.co/api/datasets/teetone/RoboReward/tree/{rr.VERSION}/val/droid?limit=1000'
# Canonical records except JPEG hashes. Pins text, video bytes, row/group, grade and exact display timeline.
EPISODES = '5b1c600340ecfe75f04ca8432fd43f25bae2f8a13a81277b0d26077d685064e7'
HISTORY = audit.ROOT/'2026-12-27'


def download(url, maximum):
    with urllib.request.urlopen(url, timeout=60) as stream:
        data = stream.read(maximum + 1)
    require(0 < len(data) <= maximum, 'unexpected download size')
    return data


def video(cache, entry, fetch):
    name, digest, size = entry
    require(rr.PATTERN.fullmatch(name) and flow.digest(digest)
            and type(size) is int and 8 < size <= 32*1024*1024, 'invalid video record')
    path = cache/(digest + '.mp4')
    require(path.is_file() or fetch, 'missing video; use --fetch for the pinned public source')
    data = path.read_bytes() if path.is_file() else download(rr.BASE + name, size)
    require(len(data) == size and data[4:8] == b'ftyp' and sha(data) == digest,
            'incorrect video size, container or SHA-256')
    if not path.exists():
        with path.open('xb') as stream:
            stream.write(data)
    return len(data)


def prepare(metadata, cache, out, fetch):
    import av
    import PIL
    require(not out.exists(), 'use a new destination')
    cache.mkdir(exist_ok=True, parents=True)
    if fetch:
        metadata.parent.mkdir(exist_ok=True, parents=True)
    raw = rr.read_or_fetch(metadata, 'metadata.jsonl', fetch)
    require(sha(raw) == rr.META, 'wrong metadata')
    tree = cache/'droid-tree.json'
    if not tree.exists() and fetch:
        data = download(TREE, 4*1024*1024)
        json.loads(data, object_pairs_hook=ratings.unique_fields)
        with tree.open('xb') as stream:
            stream.write(data)
    data = tree.read_bytes()
    catalog, sizes = {}, {}
    for file in json.loads(data, object_pairs_hook=ratings.unique_fields):
        name = file['path'].removeprefix('val/')
        require(file['path'] == 'val/' + name and name not in catalog, 'duplicate or invalid catalog path')
        catalog[name], sizes[name] = file['lfs']['oid'], file['size']
    plan = expand.plan(raw, catalog)
    items = rr.samples(raw, plan['all_rows'])
    archived, _, _ = audit.load(HISTORY)
    assets = {}
    for item in items:
        name = item['file_name']
        digest = flow.digest(catalog[name])
        require(archived[item['row']]['video'] == digest[:16], 'different archived video')
        assets.setdefault(digest, (name, digest, sizes[name]))
    require(len(assets) == 77, 'different video count')
    clips = cache/'video'
    clips.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        total_bytes = sum(pool.map(lambda entry: video(clips, entry, fetch), assets.values()))
    # The existing renderer expects a path per row. Deduplicate only in the persistent cache.
    with tempfile.TemporaryDirectory(dir=cache) as folder:
        stage = Path(folder)
        (stage/'rr-val.jsonl').write_bytes(raw)
        for item in items:
            src = clips/(catalog[item['file_name']] + '.mp4')
            dst = stage/('rr%05d.mp4' % item['row'])
            try:
                os.link(src, dst)
            except OSError:
                shutil.copyfile(src, dst)
        staged = stage/'bundle'
        rr.prepare(stage, staged, plan['all_rows'], 'six', catalog=catalog)
        for path in staged.rglob('*.jsonl'):
            path.write_bytes(path.read_bytes().replace(b'\r\n', b'\n'))
        _, _, report = verify(staged)
        report.update(catalog_sha256=sha(data), metadata_sha256=rr.META, revision=rr.VERSION,
                      video_bytes=total_bytes, av=av.__version__, pillow=PIL.__version__)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(staged, out)
    return report


def episodes(records):
    entries = [{k:v for k,v in s.items() if k != 'image_sha256'} for s in records]
    return sha(json.dumps(sorted(entries, key=lambda s:s['row']), sort_keys=True, separators=(',',':')).encode())


def check_images(records):
    by_video = {}
    for row in records:
        video_hash, image_hash = row['video_sha256'], row['image_sha256']
        require(by_video.setdefault(video_hash, image_hash) == image_hash,
                'same video mapped to different images')
    require(len(set(by_video.values())) == len(by_video), 'different frozen videos share a JPEG')


def verify(bundle):
    src = bundle/'source.jsonl'
    blind = bundle/'blind'
    manifest = blind/'inputs.jsonl'
    require(manifest.is_file(), 'missing blind manifest')
    truth, prompts, hashes, report = flow.load_source(src)
    require(report['verified_jpegs'] == report['images'] == 77, 'missing image')
    expected = {row['image_sha256'] + '.jpg' for row in prompts.values()} | {'inputs.jsonl'}
    require(not blind.is_symlink() and all(p.is_file() and not p.is_symlink() for p in blind.iterdir())
            and {p.name for p in blind.iterdir()} == expected, 'unexpected files in blind inputs')
    reference = ratings.index_rows(flow.records((bundle/'reference.jsonl').read_bytes()).values(), 'reward')
    require(reference == truth, 'reference mismatch')
    records = flow.records(src.read_bytes())
    require(episodes(records.values()) == EPISODES, 'different frozen episodes')
    check_images(records.values())
    rows, _, archived_source = audit.load(HISTORY)
    historical_inputs = json.loads((HISTORY/'measurements.json').read_bytes())['jetson']['six']['inputs_sha256']
    inputs_hash = sha(manifest.read_bytes())
    require(hashes == {inputs_hash}, 'manifest changed')
    report.update(episodes_sha256=EPISODES, inputs_sha256=inputs_hash,
                  archived_inputs_sha256=historical_inputs, archived_source_sha256=archived_source,
                  matches_archived_inputs=inputs_hash == historical_inputs,
                  matches_archived_source=report['source_sha256'] == archived_source,
                  tasks=len(records), groups=len({r['group'] for r in records.values()}),
                  positive_rows=sum(v == 5 for v in truth.values()),
                  tail_gap_rows=sum(s['penultimate_gap'] for s in records.values()))
    return rows, {sid:r['row'] for sid,r in records.items()}, report


def common(rows, before, after):
    paired = [r for r in rows.values() if audit.UNKNOWN not in (r[before], r[after])]

    def mae(group, name):
        return sum(abs(r['reference']-r[name]) for r in group)/len(group) if group else 'NA'

    groups = {r['group'] for r in paired}

    def errors(name):
        values = [mae([r for r in paired if r['group'] == g], name) for g in sorted(groups)]
        return dict(mae=mae(paired, name), equal_group_mae=sum(values)/len(values) if values else 'NA')

    return dict(before_method=before, after_method=after, answered=len(paired), groups=len(groups),
                before=errors(before), after=errors(after),
                corrected=sum(r[before] != r['reference'] == r[after] for r in paired),
                regressed=sum(r[before] == r['reference'] != r[after] for r in paired),
                new_unknown=sum(r[before] != audit.UNKNOWN == r[after] for r in rows.values()))


def metrics(rows, classes, name):
    pos, neg, changed, shorter = audit.contrasts(rows, classes)
    result = ratings.evaluate((dict(sample_id=str(i),reward=r['reference']) for i,r in rows.items()),
                              (dict(sample_id=str(i),prediction=r[name]) for i,r in rows.items()))
    a, b = audit.ordering(rows, changed, name), audit.ordering(rows, shorter, name)
    result.update(tp=sum(rows[i][name] == 5 for i in pos), fp=sum(rows[i][name] == 5 for i in neg),
                  positives=len(pos), negatives=len(neg), changed_instruction=a, shorter_clip=b,
                  both_eligible=sum(bool(changed[i] and shorter[i]) for i in pos),
                  both_strict=len(set(a['strictly_higher_rows']) & set(b['strictly_higher_rows'])))
    return result


def load_run(run, index, inputs_hash):
    """Verify the J10 manifest and recompute each terminal state from its raw text."""
    raw = (run/'run.json').read_bytes()
    meta = json.loads(raw, object_pairs_hook=ratings.unique_fields)
    require(isinstance(meta, dict) and type(meta.get('samples')) is int and meta['samples'] == len(index),
            'incorrect J10 sample count')
    require(meta.get('inputs_sha256') == inputs_hash, 'run used a different manifest')
    predictions = (run/'predictions.jsonl').read_bytes()
    details = (run/'audit.jsonl').read_bytes()
    require(meta.get('predictions_sha256') == sha(predictions), 'prediction hash mismatch')
    require(meta.get('audit_sha256') == sha(details), 'audit hash mismatch')
    guesses = ratings.index_rows(flow.records(predictions).values(), 'prediction')
    records = flow.records(details)
    require(guesses.keys() == records.keys() == index.keys(), 'run sample ID mismatch')
    counts = dict(invalid=0, abstain=0, rated=0)
    for sid, item in records.items():
        require(type(item.get('eos')) is bool and isinstance(item.get('raw'), str), 'missing EOS or text')
        guess, state = j10_host.decode(item['raw'], item['eos'])
        require(item.get('state') == state and guess == guesses[sid], 'raw text, EOS or rating mismatch')
        counts[state] += 1
    for field in ('invalid', 'abstain'):
        require(type(meta.get(field)) is int and meta[field] == counts[field], 'incorrect ' + field + ' count')
    return guesses, dict(run_sha256=sha(raw), predictions_sha256=sha(predictions),
                         audit_sha256=sha(details), **counts)


def score(bundle, run=None, control=None):
    rows, index, report = verify(bundle)
    saved = json.loads(audit.REPORT.read_bytes(), object_pairs_hook=ratings.unique_fields)
    classes = saved['repeated_instruction_rows']
    require(sha(json.dumps(classes,separators=(',',':')).encode()) == audit.CLASS_SHA256,
            'instruction classes changed')
    methods = ['constant', 'last', 'six']
    if run is not None:
        for name, folder in [('host_control', control), ('host', run)]:
            if folder is None:
                continue
            guesses, report[name+'_run'] = load_run(folder, index, report['inputs_sha256'])
            for sid, i in index.items():
                rows[i][name] = guesses[sid]
            methods.append(name)
    report.update(scope='DROID development subset. Historical last/six are same-task references only.',
                  methods={m:metrics(rows, classes, m) for m in methods},
                  paired={m:common(rows, m, methods[-1]) for m in methods[:-1]})
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(required=True, dest='cmd')
    build = cmds.add_parser('prepare')
    build.add_argument('--metadata', type=Path, required=True)
    build.add_argument('--cache', type=Path, required=True)
    build.add_argument('--fetch', action='store_true')
    evaluate = cmds.add_parser('score')
    for cmd in (build, cmds.add_parser('audit'), evaluate):
        cmd.add_argument('--bundle', type=Path, required=True)
        cmd.add_argument('--out', type=Path, required=True)
    evaluate.add_argument('--run', type=Path, required=True)
    evaluate.add_argument('--control-run', type=Path, help='another J10 run on the exact same manifest')
    a = cli.parse_args()
    require(not a.out.exists(), 'use a new report')
    require((a.bundle/'blind').resolve() not in a.out.resolve().parents, 'keep reports outside blind inputs')
    if a.cmd == 'prepare':
        result = prepare(a.metadata, a.cache, a.bundle, a.fetch)
    elif a.cmd == 'score':
        result = score(a.bundle, a.run, a.control_run)
    else:
        result = score(a.bundle)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open('x', encoding='utf8', newline='\n') as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write('\n')
    print(json.dumps({k:result[k] for k in ('tasks','groups','verified_jpegs','inputs_sha256',
                                             'matches_archived_inputs')}))


if __name__ == '__main__':
    main()
