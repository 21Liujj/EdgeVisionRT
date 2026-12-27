"""Package verified J13 runs without per-row labels, prompts, paths or media."""
import argparse
import csv
import json
from pathlib import Path
import re

import j13_flow_score as flow


def checked(path, expected):
    data = path.read_bytes()
    flow.require(flow.sha(data) == expected, 'inputs changed during export')
    return flow.records(data)


def run(source, runs, out):
    score = flow.compare(source, runs)
    rows = checked(source, score['source_sha256'])
    truth = {k: r['reward'] for k, r in rows.items()}
    for r in rows.values():
        flow.require(type(r.get('row')) is int and r['row'] >= 0
                     and re.fullmatch('[0-9]+', str(r.get('group'))), 'invalid public row or group')
    flow.require(len({r['row'] for r in rows.values()}) == len(rows), 'duplicate val_row')
    decisions, values, stats, pairs = [], {}, {}, {}
    for spec in runs:
        name, _, folder = spec.partition('=')
        result = score['runs'][name]
        pred, audit = [checked(Path(folder)/file, result['file_sha256'][file])
                       for file in ('predictions.jsonl', 'audit.jsonl')]
        values[name] = guesses = {k: r['prediction'] for k, r in pred.items()}
        stats[name] = {key: result[key] for key in ('correct', 'answered', 'tp', 'fp')}
        for ms in (300, 350):
            stats[name][f'on_time_correct_{ms}_ms'] = sum(
                guesses[k] == truth[k] and audit[k]['elapsed_ms'] <= ms for k in truth)
        for k, r in sorted(rows.items(), key=lambda item: item[1]['row']):
            decisions.append((name, r['row'], r['group'], guesses[k], audit[k]['elapsed_ms']))

    common = [k for k in truth if all(p[k] != 'UNKNOWN' for p in values.values())]
    for name, p in values.items():
        stats[name]['common_mae'] = sum(abs(p[k]-truth[k]) for k in common)/len(common) if common else 'NA'
    for base, a in values.items():
        if base not in (score['control'], 'B0', 'B2', 'O1'):
            continue
        pairs[base] = {}
        for name, b in values.items():
            if name == base:
                continue
            pair = flow.paired(truth, a, b)
            item = {key: pair[key] for key in ('common_answered', 'control_mae', 'candidate_mae', 'delta_mae')}
            gains = sum(a[k] != v == b[k] for k, v in truth.items())
            losses = sum(a[k] == v != b[k] for k, v in truth.items())
            pairs[base][name] = dict(item, all_wrong_to_correct=gains, all_correct_to_wrong=losses,
                                     all_correctness_flips=gains+losses)
    summary = dict(control=score['control'], total=len(rows), common_answered=len(common),
                   runs=stats, paired=pairs, inputs_sha256=score['inputs_sha256'],
                   note='Request-only limits are inclusive. UNKNOWN is incorrect for all-row flips. '
                        'Run MAE uses the intersection of all runs. Paired MAE uses each pair.')
    out.mkdir(parents=True, exist_ok=False)
    with (out/'decisions.csv').open('x', encoding='utf8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(('run', 'val_row', 'group', 'prediction', 'elapsed_ms'))
        writer.writerows(decisions)
    summary['decisions_sha256'] = flow.sha((out/'decisions.csv').read_bytes())
    for key, obj in [('score', score), ('summary', summary)]:
        with (out/(key+'.json')).open('x', encoding='utf8', newline='\n') as f:
            print(json.dumps(obj, indent=2, allow_nan=False), file=f)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--run', required=True, action='append', metavar='NAME=DIR')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    result = run(args.source, args.run, args.out)
    print(json.dumps(result['runs']))
