"""Compare two or more frozen J13 resident runs on the same six-panel inputs.

The first --run NAME=DIR is the control. Emit only aggregates and file
digests. Completion is the exact grade 5. An unanswered row is never a TP.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

import j13_ratings as ratings


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    require(isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value), 'invalid SHA-256')
    return value


def records(raw):
    rows = {}
    for line in raw.splitlines():
        row = json.loads(line, object_pairs_hook=ratings.unique_fields)
        sid = row.get('sample_id') if isinstance(row, dict) else None
        require(isinstance(sid, str) and sid.strip() and sid not in rows, 'invalid or duplicate sample ID')
        rows[sid] = row
    require(rows, 'empty manifest')
    return rows


def load_source(path):
    raw = path.read_bytes()
    src = records(raw)
    reference = [dict(sample_id=k, reward=s.get('reward')) for k, s in src.items()]
    truth = ratings.index_rows(reference, 'reward')
    blind = path.parent / 'blind'
    rows, verified = {}, set()
    for sid, s in src.items():
        h = digest(s.get('image_sha256'))
        digest(s.get('video_sha256'))
        require(isinstance(s.get('task'), str) and s['task'].strip(), 'missing task')
        n = s.get('frames')
        require(type(n) is int and n >= 6 and s.get('indices') == [round(i*(n-1)/5) for i in range(6)]
                and all(type(i) is int for i in s['indices']), 'not a six-frame source')
        rows[sid] = dict(sample_id=sid, task=s['task'], image_sha256=h, layout='six')
        jpg = blind / (h + '.jpg')
        if h not in verified and jpg.is_file():
            require(sha(jpg.read_bytes()) == h, 'changed source image')
            verified.add(h)
    # Exported runs may omit blind/. Rebuild the producer's JSONL in that case.
    manifest = blind / 'inputs.jsonl'
    if manifest.is_file():
        data = manifest.read_bytes()
        require(records(data) == rows, 'blind/source mismatch')
        hashes = {sha(data)}
    else:
        data = ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows.values()).encode()
        hashes = {sha(data), sha(data.replace(b'\n', b'\r\n'))}
    return truth, rows, hashes, dict(source_sha256=sha(raw), verified_jpegs=len(verified),
                                     images=len({r['image_sha256'] for r in rows.values()}))


def check_reply(a, prediction, model):
    status = a.get('status')
    require(status in (('ABSTAIN', 'ERROR') if prediction == 'UNKNOWN' else ('RATED',)),
            'status/prediction mismatch')
    elapsed = a.get('elapsed_ms')
    require(type(elapsed) in (float, int) and 0 <= elapsed < math.inf, 'invalid latency')
    reply = a.get('response')
    require(isinstance(reply, dict) and reply.get('request_id') == a['request_id']
            and reply.get('success') is True and reply.get('model') == model, 'invalid response')
    start, end = reply.get('started_mono_ns'), reply.get('finished_mono_ns')
    require(type(start) is int and type(end) is int and 0 < start <= end
            and round((end-start)/1e6, 4) == elapsed, 'inconsistent timing')
    if status == 'ERROR':
        require(a.get('error') in ('INVALID_SELECTION', 'UNFINISHED', 'TOKEN_LIMIT'), 'unexpected error')
    else:
        text = reply.get('text')
        require(isinstance(text, str) and (text.strip() == str(prediction) or
                (status == 'RATED' and re.fullmatch(rf'\[\s*{prediction}\s*\]', text.strip()))),
                'prediction differs from response')
    return elapsed


def score(folder, truth, rows, hashes):
    raw = {k: (folder / k).read_bytes() for k in ('predictions.jsonl', 'audit.jsonl', 'run.json')}
    predictions = records(raw['predictions.jsonl'])
    audit = records(raw['audit.jsonl'])
    meta = json.loads(raw['run.json'], object_pairs_hook=ratings.unique_fields)
    require(isinstance(meta, dict) and meta.get('layout') == 'six' and type(meta.get('samples')) is int
            and meta['samples'] == len(rows) and meta.get('inputs_sha256') in hashes, 'wrong input manifest')
    require(isinstance(meta.get('model'), str) and meta['model'].strip(), 'missing model')
    require(rows.keys() == predictions.keys() == audit.keys(), 'ID mismatch')
    pred = ratings.index_rows(predictions.values(), 'prediction')
    result = ratings.evaluate((dict(sample_id=k, reward=v) for k, v in truth.items()), predictions.values())
    times, requests = [], {}
    for sid, a in audit.items():
        require(a.get('image') == rows[sid]['image_sha256'], 'image mismatch')
        rid = a.get('request_id')
        require(isinstance(rid, str) and rid and rid not in requests, 'invalid request ID')
        requests[rid] = (digest(a.get('request_sha256')), a['image'])
        times.append(check_reply(a, pred[sid], meta['model']))
    wire = folder / 'requests.jsonl'
    if wire.is_file():
        data = wire.read_bytes()
        require(sha(data) == meta.get('request_stream_sha256'), 'request stream mismatch')
        lines = data.splitlines(keepends=True)
        controls = meta.get('controls', 0)
        require(type(controls) is int and controls >= 0 and len(lines) == len(rows) + controls,
                'request count mismatch')
        for line in lines[:len(rows)]:
            request = json.loads(line, object_pairs_hook=ratings.unique_fields)
            rid = request.get('request_id') if isinstance(request, dict) else None
            require(isinstance(rid, str) and rid in requests, 'unknown request')
            expected, image = requests.pop(rid)
            messages = request.get('messages')
            require(expected == sha(line) and isinstance(messages, list) and messages
                    and isinstance(messages[-1], dict), 'request mismatch')
            paths = messages[-1].get('image_paths')
            require(isinstance(paths, list) and len(paths) == 1 and isinstance(paths[0], str)
                    and Path(paths[0]).name == image+'.jpg', 'request image mismatch')
    times.sort()
    p50, p95 = median(times), times[(95*len(times)+99)//100-1]
    errors = sum(a['status'] == 'ERROR' for a in audit.values())
    require(meta.get('request_p50_ms') == p50 and meta.get('request_p95_ms') == p95
            and meta.get('errors') == errors, 'inconsistent run statistics')
    result.update(tp=sum(pred[k] == 5 and v == 5 for k, v in truth.items()),
                  fp=sum(pred[k] == 5 and v < 5 for k, v in truth.items()),
                  runtime_errors=errors, model_abstentions=result['abstained']-errors,
                  request_p50_ms=p50, request_p95_ms=p95, verified_request_stream=wire.is_file(),
                  file_sha256={k: sha(data) for k, data in raw.items()},
                  artifacts={k: digest(meta[k]) for k in ('runner_sha256', 'binary_sha256', 'plugin_sha256',
                             'prompt_code_sha256', 'parser_sha256', 'system_sha256', 'request_stream_sha256')
                             if k in meta})
    return pred, result, (meta['inputs_sha256'], meta['model'])


def paired(truth, control, candidate):
    common = [(v, control[k], candidate[k]) for k, v in truth.items()
              if 'UNKNOWN' not in (control[k], candidate[k])]
    n = len(common)
    a = [abs(v-x) for v, x, _ in common]
    b = [abs(v-y) for v, _, y in common]
    return dict(common_answered=n,
                control_mae=sum(a)/n if n else 'NA', candidate_mae=sum(b)/n if n else 'NA',
                delta_mae=(sum(b)-sum(a))/n if n else 'NA',
                better=sum(y < x for x, y in zip(a, b)), worse=sum(y > x for x, y in zip(a, b)),
                tied=sum(y == x for x, y in zip(a, b)),
                prediction_flips=sum(x != y for _, x, y in common),
                completion_gained=sum(x != 5 and y == 5 for _, x, y in common),
                completion_lost=sum(x == 5 and y != 5 for _, x, y in common),
                wrong_to_correct=sum(x != v == y for v, x, y in common),
                correct_to_wrong=sum(x == v != y for v, x, y in common),
                answer_gained=sum(control[k] == 'UNKNOWN' and candidate[k] != 'UNKNOWN' for k in truth),
                answer_lost=sum(control[k] != 'UNKNOWN' and candidate[k] == 'UNKNOWN' for k in truth))


def compare(source, runs):
    require(len(runs) >= 2, 'supply at least two runs')
    truth, rows, hashes, report = load_source(source)
    scores, pairs = {}, {}
    for spec in runs:
        name, _, directory = spec.partition('=')
        require(re.fullmatch('[A-Za-z][A-Za-z0-9_-]{0,39}', name) and name not in scores
                and directory.strip(), 'expected unique NAME=DIR')
        pred, stats, identity = score(Path(directory), truth, rows, hashes)
        if not scores:
            control, baseline, key = name, pred, identity
        else:
            require(identity == key, 'input or model mismatch')
            pairs[name] = paired(truth, baseline, pred)
        scores[name] = stats
    report.update(control=control, total=len(rows), inputs_sha256=key[0], runs=scores, paired=pairs,
                  note='TP/FP use prediction 5. MAE and flips compare common answers. Delta is candidate minus '
                       'control. Answer gains/losses use all rows. Request latency includes all measured rows '
                       'excluding repeat controls. P50 is median and P95 is nearest rank.')
    return report


def run(source, runs, out):
    report = compare(source, runs)
    with out.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--run', required=True, action='append', metavar='NAME=DIR')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    try:
        run(args.source, args.run, args.out)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
