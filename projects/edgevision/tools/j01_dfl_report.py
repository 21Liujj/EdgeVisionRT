"""Cross-check the archived 2026-12-30 J01 DFL experiment without inference."""
import argparse
from collections import Counter
import csv
import io
import json
import math
from pathlib import Path
from statistics import median

from j01_dfl_control import summarize as delta_summary
from j01_dfl_replay import verify as verify_droid
from j01_ptq_pairs import FROZEN, sha, summarize as paired_summary
from j09_object_score import check, digest, integer, unique


ROOT = FROZEN.parents[2]/'2026-12-30'
ARMS = ('fp16', 'mixed', 'dfl', 'retest', 'rebuilt', 'ablate')
REBUILT = '38e3bd4dae6b3ce26356a5c57f4da2219d00ad9e70f9c8f05069b423b4e03b3f'
REPORTS = ('dfl-control', 'ptq-pairs', 'ptq-restore', 'dfl-ort', 'dfl-droid',
           'rebuilt-control', 'rebuilt-pairs', 'same-build-droid')
# Bind the counts, timings and layer tables even where raw trtexec exports are board-only.
ARCHIVE = '0aaf53aa67e0eb931e488ceb290717d945bc86f44130010822759416a5252fc5'
RESTORED = '77c33b94aaf5b127bf0a53150ba4e83d8eb185ce9895859c6fa6d8dc2ccd3557'
ENGINE = '75c9ff40b9d9020df21cbea7a02664660acd988b5017e8d813d16eeda50d1fdd'


def load(root):
    paths = [FROZEN, FROZEN.with_name('droid.csv')]
    paths.extend(root/f'j01-{k}.json' for k in REPORTS)
    paths.extend(root/f'j01-{a}-{file}' for a in ARMS for file in ('profile.json', 'layers.csv'))
    data, hashes = {}, {}
    for path in paths:
        raw = path.read_bytes().replace(b'\r\n', b'\n')
        hashes[path.name] = sha(raw)
        data[path.stem] = (json.loads(raw, object_pairs_hook=unique) if path.suffix == '.json'
                           else list(csv.DictReader(io.StringIO(raw.decode('utf8')))))
    return data, sha(json.dumps(hashes, sort_keys=True).encode())


def profile(runs, layers):
    check([x['run'] for x in runs] == [1, 2, 3], 'expected three profile runs')
    check(layers and len({x['name'] for x in layers}) == len(layers)
          and all(row['index'] == str(i) for i, row in enumerate(layers)), 'layer identities')
    typed = 'type' in layers[0]
    for row in layers:
        values = [float(row[f'{key}_{i}']) for key in ('averageMs', 'medianMs', 'percentage')
                  for i in (1, 2, 3)]
        check(all(math.isfinite(v) and v >= 0 for v in values), 'layer range')
        check(median(values[:3]) == float(row['median_of_run_means_ms']), 'layer median')
    layout = set()
    for i, run in enumerate(runs, 1):
        files = run['files']
        check(set(files) == {f'{s}-{i}.json' for s in ('layers', 'times', 'profile')}, 'raw files')
        for token in files.values():
            digest(token)
        layout.add(files[f'layers-{i}.json'])
        check(integer(run['timed_count']) > 0 and integer(run['profiled_count']) > 0, 'run count')
        for key in ('computeMs', 'latencyMs', 'h2dMs', 'd2hMs'):
            q = run['timings'][key]
            check(0 <= q['p50'] <= q['p95'] <= q['p99'] < math.inf, 'timing quantiles')
        means = [float(x[f'averageMs_{i}']) for x in layers]
        pct = [float(x[f'percentage_{i}']) for x in layers]
        total = sum(means)
        check(total > 0 and sum(v > 0 for v in means) == run['positive_entries'], 'active layers')
        check(abs(sum(pct)-100) < .1 and all(abs(x*100/total-y) < .001
                                            for x, y in zip(means, pct)), 'layer percentage')
        by_name = sum(v for x, v in zip(layers, pct) if 'Reformatting' in x['name'])
        check(abs(by_name-run['reformat_name_pct']) < 1e-9, 'name aggregate')
        if typed:
            by_type = sum(v for x, v in zip(layers, pct) if x['type'] == 'Reformat')
            check(abs(by_type-run['reformat_type_pct']) < 1e-9, 'type aggregate')
        else:
            check(run['reformat_type_pct'] is None, 'missing layer types')
    check(len(layout) == 1, 'engine layout changed')
    for kind in ('times', 'profile'):
        check(len({r['files'][f'{kind}-{r["run"]}.json'] for r in runs}) == 3, 'reused raw run')
    softmax = [r for r in layers if r['name'] == '/model.22/dfl/Softmax']
    conv = [r for r in layers if r['name'].endswith('/model.22/dfl/conv/Conv')
            and r.get('type', 'CaskConvolution') == 'CaskConvolution']
    check(len(conv) == len(softmax) == 1, 'missing DFL layers')
    timings = {k: {p: median(r['timings'][k][p] for r in runs) for p in ('p50', 'p95', 'p99')}
               for k in ('computeMs', 'latencyMs')}
    return dict(timed=sum(r['timed_count'] for r in runs), profiled=sum(r['profiled_count'] for r in runs),
                median_of_run_quantiles=timings, layout=layout.pop(), layers=len(layers),
                reformat_count=sum(r['type'] == 'Reformat' for r in layers) if typed else None,
                reformat_pct=[r['reformat_type_pct'] for r in runs] if typed else None,
                dfl_conv_ms=float(conv[0]['median_of_run_means_ms']), conv_inputs=conv[0].get('Inputs'),
                conv_outputs=conv[0].get('Outputs'), softmax_ms=float(softmax[0]['median_of_run_means_ms']))


def quality(pairs, old):
    check(pairs['summary'] == paired_summary(pairs, old), 'paired summary')
    check(pairs['order'][-3:] == ['fp16', 'mixed', 'candidate']
          and pairs['runs']['candidate']['model'] == ENGINE, 'unexpected engine')
    # Bits represent matched GT above .25 under FP16, mixed and restored DFL respectively.
    counts = Counter(''.join('1' if c == 'H' else '0' for c in states[-3:])
                     for _, rows in pairs['images'] for _, _, states in rows)
    check(sum(counts.values()) == 1361 and counts['101'] == counts['110'] == 6,
          'three-way GT transitions')
    diff = pairs['summary']['mixed_to_candidate']['all']
    check(diff['lost'] == counts['110']+counts['010'] and diff['gained'] == counts['101']+counts['001'],
          'net transition mismatch')
    return dict(fp16_mixed_dfl=dict(sorted(counts.items())), mixed_to_dfl=diff,
                recovered_fp16=counts['101'], newly_lost_fp16=counts['110'])


def controls(data, old):
    graph, ort = data['j01-ptq-restore'], data['j01-dfl-ort']
    split = old['split']
    check(graph['held'] == len(split['held']) == 168
          and graph['calibration'] == len(set(split['calibration'])) == 32
          and graph['input_sha256']['float13.onnx'] == split['control_sha256']
          and graph['input_sha256']['conv-qdq.onnx'] == split['candidate_sha256']
          and graph['output_sha256'] == ort['model'] == RESTORED, 'graph identity')
    check(graph['target'] == '/model.22/dfl/conv/Conv' and graph['before']['operators'] == split['operators']
          and graph['after']['operators'] == dict(Conv=64, QuantizeLinear=121, DequantizeLinear=184)
          and graph['before']['nodes']-graph['after']['nodes'] == 5, 'graph change')
    check(ort['truth'] == old['eval']['qdq']['truth'] and set(ort['outputs']) == set(map(str, split['held']))
          and ort['metrics']['images'] == 168 and len(ort['metrics']['stats']) == 12, 'ORT inputs')
    expected = {'ort': [split['candidate_sha256'], RESTORED], 'trt': [old['robot']['candidate'], ENGINE]}
    result = {}
    for name, models in expected.items():
        item = data['j01-dfl-control'][name]
        check(item['models'] == models and [e['id'] for e in item['rows']] == split['held'],
              'negative control inputs')
        counts = delta_summary(item['rows'])
        check(counts == item['summary'], 'negative control summary')
        check((counts['score_changed']['elements'] == 0) == (name == 'ort'), 'negative control scores')
        result[name] = counts
    return result


def droid(data, baseline):
    verify_droid(data)
    check(data['dfl'] == ENGINE and len(baseline) == 154, 'DROID identity')
    archived = {(r['jpeg_digest16'], r['label']): r for r in baseline}
    check(len(archived) == 154, 'duplicate DROID baseline')
    for r in data['rows']:
        for label in ('cup', 'bottle'):
            old = archived.get((r['id'], label))
            peak = r['mixed'][label+'_peak']
            check(old and r['mixed'][label] == int(old['mixed_boxes'])
                  and peak['score'] == float(old['mixed_peak']) and peak['winner'] == int(old['mixed_argmax'])
                  and peak['xywh'] == list(map(float, old['mixed_cxcywh'].split())), 'DROID baseline')
    return dict(agreement=data['agreement'], timing=data['timing'])


def rebuild_check(data, old):
    from j01_dfl_replay import compare
    from j01_ptq_pairs import changes
    base = data['j01-rebuilt-pairs']
    ablated = data['j01-ptq-pairs']
    check(base['summary'] == paired_summary(base, old) and base['order'] == ablated['order']
          and base['subset_sha256'] == ablated['subset_sha256']
          and base['runs']['candidate']['model'] == REBUILT, 'rebuilt engine')
    states = []
    # Both reports iterate the exact same annotations in ascending id order.
    for (a, rows), (b, result) in zip(base['images'], ablated['images'], strict=True):
        check(a == b and len(rows) == len(result), 'paired frame count')
        for x, y in zip(rows, result):
            check(x[:2] == y[:2] and x[2][:-1] == y[2][:-1], 'paired annotation order')
            states.append(x[2][-1]+y[2][-1])
    check(len(states) == 1361, 'paired GT count')
    for key, name in [('mixed', old['robot']['candidate']), ('dfl', ENGINE)]:
        arm = data['j01-rebuilt-control'][key]
        check(arm['models'] == [name, REBUILT] and
              [r['id'] for r in arm['rows']] == old['split']['held'] and
              delta_summary(arm['rows']) == arm['summary'], 'rebuilt negative control')
    same = data['j01-same-build-droid']
    initial = data['j01-dfl-droid']
    check(same['reference'] == REBUILT and same['candidate'] == ENGINE
          and same['input_set'] == initial['input_set'] and same['frames'] == 77
          and same['confidence'] == .25, 'DROID engines')
    paired = []
    for a, b in zip(same['rows'], initial['rows'], strict=True):
        check(a['jpeg_digest16'] == b['id'] and a['candidate'] == b['dfl'], 'DROID DFL drift')
        paired.append(dict(id=b['id'], mixed=a['reference'], dfl=a['candidate']))
    agreement = compare(paired)
    for name, r in agreement.items():
        check(same['summary'][name] == dict(both=r['both'], neither=r['neither'],
              reference_only=r['lost'], candidate_only=r['added']), 'DROID agreement')
    return dict(agreement=agreement, transitions=changes(states, 0, 1),
                controls={k:v['summary'] for k,v in data['j01-rebuilt-control'].items()})


def report(root=ROOT):
    data, key = load(root)
    old, pairs = data['metrics'], data['j01-ptq-pairs']
    profiles = {a: profile(data[f'j01-{a}-profile'], data[f'j01-{a}-layers']) for a in ARMS}
    check(profiles['dfl']['layout'] == profiles['retest']['layout'] == profiles['ablate']['layout'],
          'repeat layout')
    result = dict(archive_sha256=key, profiles=profiles, transitions=quality(pairs, old),
                  controls=controls(data, old), droid=droid(data['j01-dfl-droid'], data['droid']))
    metrics = {k: pairs['runs'][k]['metrics'] for k in ('fp16', 'mixed', 'qdq', 'candidate')}
    metrics['ort_dfl'] = data['j01-dfl-ort']['metrics']
    for m in metrics.values():
        check(m['images'] == 168 and m['stats'][:3] == [m[k] for k in ('AP', 'AP50', 'AP75')], 'AP')
    result['rebuild'] = rebuild_check(data, old)
    metrics['rebuilt'] = data['j01-rebuilt-pairs']['runs']['candidate']['metrics']
    check(metrics['rebuilt']['images'] == 168 and metrics['rebuilt']['stats'][0] == metrics['rebuilt']['AP'],
          'rebuilt AP')
    result['ap_percent'] = {k: 100*m['AP'] for k, m in metrics.items()}
    check(key == ARCHIVE, 'archived evidence changed')
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=ROOT, help='directory of December 30 J01 evidence')
    cli.add_argument('--out', type=Path, help='optional new JSON file')
    args = cli.parse_args()
    body = json.dumps(report(args.root), allow_nan=False, indent=2)
    if args.out:
        with args.out.open('x', encoding='utf8') as f:
            f.write(body+'\n')
    print(body)
