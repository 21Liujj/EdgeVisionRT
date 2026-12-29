"""Check class scores as a negative control for the box-only DFL ablation."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

from j01_ptq import digest, image, split
from j01_ptq_eval import predict, check


def delta(a, b):
    check(a.shape == b.shape == (1, 84, 8400) and a.dtype == b.dtype == np.float32,
          'wrong tensor')
    check(np.isfinite(a).all() and np.isfinite(b).all(), 'nonfinite')
    x, y = a[0, 4:], b[0, 4:]
    check(0 <= min(x.min(), y.min()) and max(x.max(), y.max()) <= 1, 'bad score')
    return dict(box_changed=int(np.count_nonzero(a[0, :4] != b[0, :4])),
                box_max_px=float(np.abs(a[0, :4]-b[0, :4]).max()),
                score_changed=int(np.count_nonzero(x != y)),
                score_max=float(np.abs(x-y).max()),
                crossed=int(np.count_nonzero((x > .25) != (y > .25))))


def summarize(rows):
    check(len(rows) == 168 and len({r['id'] for r in rows}) == 168, 'held set')
    for r in rows:
        for k in ('box_changed', 'score_changed', 'crossed'):
            check(type(r[k]) == int and 0 <= r[k] <= 8400*(4 if k == 'box_changed' else 80), k)
        check(r['crossed'] <= r['score_changed'] and
              math.isfinite(r['box_max_px']) and r['box_max_px'] >= 0 and
              0 <= r['score_max'] <= 1 and
              bool(r['box_changed']) == bool(r['box_max_px']) and
              bool(r['score_changed']) == bool(r['score_max']), 'bad ranges')
    return dict(frames=len(rows), box_max_px=max(r['box_max_px'] for r in rows),
                score_max=max(r['score_max'] for r in rows),
                **{k:dict(images=sum(bool(r[k]) for r in rows), elements=sum(r[k] for r in rows))
                   for k in ('box_changed', 'score_changed', 'crossed')})


def measure(paths, logs, corpus):
    source = [json.loads(p.read_bytes()) for p in logs]
    models = [digest(p.read_bytes()) for p in paths]
    check(models == [d['model'] for d in source] and len(set(models)) == 2, 'wrong engines')
    _, held = split(corpus)
    check(len({d['truth'] for d in source}) == 1 and
          all(set(d['outputs']) == {str(r['image_id']) for r in held} for d in source), 'wrong evaluation')
    rows = []
    with predict(paths[0]) as a, predict(paths[1]) as b:
        for r in held:
            x = image(corpus, r)
            u, v = a(x), b(x)
            key = r['image_id']
            check(all(digest(y.tobytes()) == d['outputs'][str(key)] for y, d in zip((u,v), source)),
                  'raw output drift on image '+str(key))
            rows.append(dict(id=key, **delta(u, v)))
    return dict(models=models, rows=rows, summary=summarize(rows))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for opt in ('qb', 'work', 'corpus', 'out'):
        cli.add_argument('--'+opt, required=True, type=Path)
    cli.add_argument('--rebuilt', action='store_true', help='compare a new build of the unmodified QDQ')
    o = cli.parse_args()
    result = {}
    pairs = [
        ('ort', [o.qb/'conv-qdq.onnx', o.work/'restore/dfl-float.onnx'],
         [o.qb/'qdq/run.json', o.work/'ort/run.json']),
        ('trt', [o.qb/'mixed.engine', o.work/'dfl.engine'],
         [o.qb/'mixed/run.json', o.work/'dfl/run.json'])]
    if o.rebuilt:
        model, log = o.work/'rebuilt.engine', o.work/'rebuilt/run.json'
        pairs = [('mixed', [o.qb/'mixed.engine', model], [o.qb/'mixed/run.json', log]),
                 ('dfl', [o.work/'dfl.engine', model], [o.work/'dfl/run.json', log])]
    for name, paths, logs in pairs:
        result[name] = measure(paths, logs, o.corpus)
        print(name, result[name]['summary'], flush=True)
    with o.out.open('x') as out:
        json.dump(result, out, allow_nan=False, separators=(',', ':'))
        out.write('\n')
