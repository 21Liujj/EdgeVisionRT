"""Recompute the public task and latency aggregates, without any media or third-party imports."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'tools'))
from j09_power import integrate


ROOT = Path(__file__).resolve().parent


def check(cond, what):
    if not cond:
        raise ValueError(what)


def load(name):
    return json.loads((ROOT/name).read_text(encoding='utf8'))


def main():
    scores = load('score.json')
    with (ROOT.parent/'ratings.csv').open(encoding='utf-8-sig') as f:
        ground = {r['val_row']: int(r['reference']) for r in csv.DictReader(f)}
    with (ROOT/'paired.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    for tag in ('control','pruned','pruned_repeat','control_repeat','fused'):
        part = [r for r in rows if r['run'] == tag]
        pred = {r['val_row']: r['prediction'] for r in part}
        check(len(part) == len(pred) == len(ground) == scores['total'] and ground.keys() == pred.keys(), tag)
        check(all(p in ('1','2','3','4','5','UNKNOWN') for p in pred.values()), 'grade')
        valid = {k: int(p) for k, p in pred.items() if p != 'UNKNOWN'}
        timings = sorted(float(r['elapsed_ms']) for r in part)
        summary = dict(correct=sum(ground[k] == v for k, v in valid.items()), answered=len(valid),
                       tp=sum(ground[k] == 5 and v == 5 for k, v in valid.items()),
                       fp=sum(ground[k] != 5 and v == 5 for k, v in valid.items()),
                       absolute_error_sum=sum(abs(ground[k]-v) for k, v in valid.items()),
                       request_p50_ms=median(timings), request_p95_ms=timings[(95*len(part)+99)//100-1])
        check(all(scores['runs'][tag][k] == v for k, v in summary.items()), tag)
        print(tag, summary)
    with (ROOT/'tasks.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    tasks = load('task-score.json')
    check(len(rows) == len(ground) and {r['val_row'] for r in rows} == ground.keys(), 'task IDs')
    check(tasks['inputs_sha256'] == scores['inputs_sha256'], 'input mismatch')
    for name in ('every_frame','adaptive'):
        values = tasks['runs'][name]
        hits = sum(str(ground[r['val_row']]) == r[name] for r in rows)
        check(hits == values['correct'] and sum(r[name] != 'UNKNOWN' for r in rows) == values['answered']
              and sum(r[name] == '5' for r in rows) == values['tp']+values['fp'], 'task accuracy')
        details = load(name+'-det.json')
        raw = (ROOT/(name+'-rail.json')).read_bytes()
        check(hashlib.sha256(raw).hexdigest() == details['power_sha256'], 'power trace')
        trace = json.loads(raw)
        j = integrate(trace['samples_ns_mv_ma'], trace['window_ns'], None)['joules']
        check(abs(j-details['joules']) < .0001, 'joules')
        print(name, hits, round(j, 2))
    for filename in ('paced.json', 'repeat.json', 'power.json'):
        bench = load(filename)
        check(set(bench) == {'idle', 'cpu', 'qwen', 'recovery'}, 'arms')
        check(bench['qwen']['queries'][0]['model']['choice'] == 1, 'qwen evidence')
        for mode, arm in bench.items():
            t = sorted(arm['age_trace_ms'])
            check(len(t) == arm['frames'] and sum(v <= 1000/30 for v in t) == arm['on_time']
                  and t[(99*len(t)+99)//100-1] == arm['age_ms']['p99'], mode)
            if arm.get('power'):
                r = arm['power']
                measured = integrate(r['samples_ns_mv_ma'], r['window_ns'], arm['on_time'])
                check(abs(measured['mj_per_on_time'] - r['mj_per_on_time']) < .0001, 'on-time energy')
            print(filename, mode, arm['on_time'], arm['age_ms']['p99'])
    det, bag, sched = load('summary.json'), load('verify.json'), load('adaptive.json')
    check(bag['counts'] == dict(perception=det['frames'], decision=det['tasks']) and
          bag['total'] == det['frames'] + det['tasks'] and
          det['tracks_sha256'] == bag['input_sha256']['tracks'] == sched['tracks_sha256'], 'binding')
    print('full / adaptive', sched['full']['detections'], sched['adaptive']['detections'])
    n = sched['full']['frames']
    check(n == sched['adaptive']['frames'] == sum(sched['clip_frames']) and
          n-sched['adaptive']['detections'] == sched['adaptive']['skipped'], 'scheduler')
    for group in sched['adaptive']['agreement'].values():
        check(group['matched']/group['reference_boxes'] == group['matched_over_reference'], 'agreement')


if __name__ == '__main__':
    main()
