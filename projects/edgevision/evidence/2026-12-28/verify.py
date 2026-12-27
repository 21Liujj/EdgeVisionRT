"""Verify archived task, energy and delivery metrics offline with Python 3."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
OLD = BASE.parent/'2026-12-27'
sys.path.insert(0, str(BASE.parents[1]/'tools'))
from j09_power import integrate


def check(ok, label):
    if not ok:
        raise ValueError(label)


def read(file, digest=None):
    raw = file.read_bytes()
    if digest:
        check(hashlib.sha256(raw).hexdigest() == digest, file.name)
    return json.loads(raw)


def stream(name):
    d = read(BASE/(name+'-summary.json'))
    trace = read(BASE/(name+'-trace.json'), d['trace_sha256'])
    rows, evicted = trace['rows'], trace['evicted']
    check(sorted([r['id'] for r in rows]+evicted) == list(range(d['input_frames'])), name)
    done = [r for r in rows if r['reason'] != 'drop']
    timely = [r for r in done if r['age_ns'] <= 10**9//30]
    check([len(evicted), len(rows)-len(done), len(done)-len(timely), len(timely)] ==
          [d[k] for k in ('evicted','expired','late','on_time')], name)
    ages = sorted(r['age_ns']/1e6 for r in done)
    check(ages[math.ceil(.95*len(done))-1] == d['age_ms']['95'], name)
    t = [0]+[r['id']*10**9//30+r['age_ns'] for r in timely]+[d['elapsed_ns']]
    check(max(b-a for a,b in zip(t,t[1:]))/1e6 == d['max_on_time_gap_ms'], name)
    if d['review']:
        check(len(trace['reviews']) == d['review']['delivered'], name)
    print(name, 'on time', len(timely), 'of', d['input_frames'])


def main():
    stats = read(BASE/'summary.json')
    with (OLD/'ratings.csv').open(encoding='utf-8-sig') as f:
        gt = {r['val_row']:int(r['reference']) for r in csv.DictReader(f)}
    check(len(gt) == stats['total'] and list(gt.values()).count(5) == 21, 'references')
    raw = (BASE/'decisions.csv').read_bytes()
    check(hashlib.sha256(raw).hexdigest() == stats['decisions_sha256'], 'predictions')
    rows = list(csv.DictReader(raw.decode().splitlines()))
    arms = ('B0','B1','B2','O1','O2')
    check(len(rows) == len(gt)*len(arms), 'coverage')
    common = set(gt)-{r['val_row'] for r in rows if r['prediction']=='UNKNOWN'}
    check(len(common) == stats['common_answered'], 'common')
    plans = (BASE/'plans.json').read_bytes()
    check(json.loads(plans)['inputs_sha256'] == stats['inputs_sha256'], 'plan inputs')
    old = {'B0':'every_frame','B2':'adaptive'}
    baseline = read(OLD/'flow/every_frame-det.json')
    for arm in arms:
        part = [r for r in rows if r['run'] == arm]
        pred = {r['val_row']:r['prediction'] for r in part}
        check(len(part) == len(gt) and pred.keys() == gt.keys(), arm)
        hits = {k for k in gt if pred[k] == str(gt[k])}
        m = stats['runs'][arm]
        check(m['correct'] == len(hits) and m['answered'] == sum(p!='UNKNOWN' for p in pred.values()), arm)
        check(m['tp'] == sum(gt[k]==5 for k in hits) and
              m['fp'] == sum(gt[k]!=5 and pred[k]=='5' for k in gt), arm)
        check(m['common_mae'] == sum(abs(int(pred[k])-gt[k]) for k in common)/len(common), arm)
        for ms in (300,350):
            check(m[f'on_time_correct_{ms}_ms'] == sum(r['val_row'] in hits and
                  float(r['elapsed_ms'])<=ms for r in part), arm)
        p, stem = (OLD/'flow', old[arm]) if arm in old else (BASE, arm)
        d = read(p/(stem+'-det.json'))
        check(all(d[k] == baseline[k] for k in ('engine_sha256','mapping_sha256','frames')), arm)
        if arm == 'O2':
            check(hashlib.sha256(plans).hexdigest() == d['plan_sha256'], 'plan')
        power = read(p/(stem+'-rail.json'), d['power_sha256'])
        energy = integrate(power['samples_ns_mv_ma'], power['window_ns'], None)['joules']
        check(abs(energy-d['joules']) < .0001, arm)
        calls = d['timing']['detections'] if arm in old else d['frames']-d['counts']['track']
        print(arm, len(hits), 'correct, calls', calls, 'joules', round(energy,2))
        stream('stress-'+arm)
    stream('event')


if __name__ == '__main__':
    main()
