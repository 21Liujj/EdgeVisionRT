"""Exact grade by a model-request deadline. UNKNOWN, errors and late answers receive no credit."""
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def score(ref, results, ms):
    if ref.keys() != results.keys():
        raise ValueError('mismatched row IDs')
    eligible = {k: int(p) for k, (p, delay) in results.items() if p != 'UNKNOWN' and delay <= ms}
    return (len(eligible), sum(v == ref[k] for k, v in eligible.items()),
            sum(v == ref[k] == 5 for k, v in eligible.items()),
            sum(v == 5 and ref[k] != 5 for k, v in eligible.items()))


def main():
    labels = {r['val_row']: r for r in rows(ROOT.parent/'ratings.csv')}
    ref = {k: int(r['reference']) for k,r in labels.items()}
    runs = {}

    def add(name, k, pred, delay):
        by_row = runs.setdefault(name, {})
        if k in by_row or pred not in ('UNKNOWN','1','2','3','4','5') or not 0 < delay < 60000:
            raise ValueError('invalid observation')
        by_row[k] = (pred, delay)

    for row in rows(ROOT.parent/'service.csv'):
        k = row['val_row']
        for name in ('last','six','rubric'):
            add(name, k, labels[k][name], int(row[name+'_100ns'])/10000)
    for r in rows(ROOT/'paired.csv'):
        add(r['run'], r['val_row'], r['prediction'], float(r['elapsed_ms']))
    for r in rows(ROOT/'tasks.csv'):
        k = r['val_row']
        if runs['fused'][k] != (r['every_frame'], float(r['every_frame_ms'])):
            raise ValueError('wrong full-frame control')
        add('adaptive', k, r['adaptive'], float(r['adaptive_ms']))
    print('N', len(ref), 'completed', sum(x == 5 for x in ref.values()))
    print('run | 300 ms (rated, correct, TP, FP) | 350 ms | no deadline')
    for name, run in runs.items():
        print(name, *(score(ref, run, ms) for ms in (300,350,float('inf'))))


if __name__ == '__main__':
    main()
