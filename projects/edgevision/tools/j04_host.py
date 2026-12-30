"""Rank one extra RTMDet proposal. Never changes a strong detection or a live service.

Fit on the 14 previously examined clips. Evaluate only after freezing the fit
and the new source trajectories. Features consume boxes only. See docs/j04-host.md.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from j04_bottle import fingerprint, propose, replay
from j04_robot_score import read, WATCH
from j09_object_score import check, decode, iou, load_source, sha

MODEL = '7073920079fae86c7a341eedd10be88ede80ec8832501d76b0116faed24b35b0'
FEATURES = ['score', 'short_edge', 'abs_log_aspect', 'center_distance',
            'previous_iou', 'other_class_iou', 'same_class_strong_iou']
FROZEN = Path(__file__).resolve().parents[1] / 'evidence' / '2026-12-29'


def save(path, result):
    with path.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


def pool_features(boxes, previous):
    """Only use the current detection list and the preceding frame's detections."""
    pool = [b for b in boxes if b[0] in WATCH and .10 <= b[1] < .30]
    feats = []
    for cls, score, x, y, u, v in pool:
        rect = [x, y, u, v]

        def overlap(group):
            return max((iou(rect, b[2:]) for b in group), default=0.)

        feats.append([score, np.log1p(min(u-x, v-y)), abs(np.log((u-x)/(v-y))),
                      np.hypot((x+u)/320-1, (y+v)/180-1),
                      overlap(b for b in previous if b[0] == cls and b[1] >= .10),
                      overlap(b for b in boxes if b[0] != cls and b[1] >= score),
                      overlap(b for b in boxes if b[0] == cls and b[1] >= .30)])
    return pool, np.asarray(feats, dtype=np.float64).reshape(-1, len(FEATURES))


def frames(rows):
    for k in sorted(rows):
        e, i = k
        boxes = rows[k]['boxes']
        previous = rows[e, i-1]['boxes'] if i else []
        strong, weak, _ = propose(boxes, [], [])
        pool, features = pool_features(boxes, previous)
        yield k, strong, weak['weak10'], pool, features


def hit(b, category, truth):
    return b is not None and b[0] == category and iou(b[2:], truth) >= .5


def fit(rows, episodes, truth):
    xx, yy = [], []
    for k, strong, weak, pool, feats in frames(rows):
        c = episodes[k[0]]['class_id']
        if any(hit(b, c, truth[k]) for b in strong):
            continue
        xx.extend(feats)
        yy.extend(int(hit(b, c, truth[k])) for b in pool)
    check(0 < sum(yy) < len(yy), 'training needs both gains and non-gains')
    x = np.asarray(xx)
    y = np.asarray(yy, dtype=np.float64)
    mu, sigma = x.mean(0), x.std(0).clip(min=1e-6)
    design = np.column_stack([np.ones(len(x)), (x-mu)/sigma])
    # Fixed L2 penalty on slopes. Fit a proposal score, not a probability of object presence.
    reg = np.diag([0.] + [10.]*len(FEATURES))
    weights = np.zeros(design.shape[1])
    for _ in range(30):
        p = 1./(1.+np.exp(np.clip(-design@weights, -50, 50)))
        gradient = design.T@(p-y) + reg@weights
        hessian = (design.T*(p*(1-p)))@design + reg
        update = np.linalg.solve(hessian, gradient)
        weights -= update
        if abs(update).max() < 1e-8:
            break
    else:
        raise RuntimeError('proposal fit did not converge')
    return dict(features=FEATURES, mean=mu.tolist(), scale=sigma.tolist(), weights=weights.tolist(),
                proposals=len(y), gains=sum(yy), l2=10, detector=MODEL)


def select(pool, features, model):
    if not pool:
        return None
    check(model['features'] == FEATURES and model['detector'] == MODEL, 'wrong ranker version')
    w = model['weights']
    scores = ((features-model['mean'])/model['scale'])@w[1:] + w[0]
    check(np.isfinite(scores).all(), 'invalid scores')
    return pool[int(scores.argmax())]


def blind(rows, model):
    for k, strong, weak, pool, features in frames(rows):
        yield k, strong, dict(base=None, weak10=weak,
                              score=max(pool, key=lambda b: b[1], default=None),
                              ranked=select(pool, features, model)), pool


def summary(events):
    """Each event is (episode, frame, phase, hit, added, gain, lost_vs_score, won_vs_score)."""
    result = Counter(frames=0, hits=0, added=0, gains=0, lost_vs_score=0, won_vs_score=0)
    previous, run, longest = None, 0, 0
    for e, i, phase, success, added, gain, lost, won in events:
        if previous != (e, i-1):
            run = 0
        run = 0 if success else run+1
        longest = max(longest, run)
        previous = (e, i)
        result.update(dict(frames=1, hits=int(success), added=int(added), gains=int(gain),
                           lost_vs_score=int(lost), won_vs_score=int(won)))
    return dict(result, longest_miss_frames=longest)


def evaluate(rows, episodes, truth, phases, model, extras=None):
    check(set(rows) == set(truth) == set(phases), 'incomplete Primary coverage')
    events, upper = defaultdict(list), Counter()
    costs = Counter(crops=0, crop_candidates=0, crop_gains=0)
    for k, strong, picks, pool in blind(rows, model):
        e, i = k
        cls, rect = episodes[e]['class_id'], truth[k]
        baseline = any(hit(b, cls, rect) for b in strong)
        succeeds = baseline or hit(picks['score'], cls, rect)
        upper[e] += int(baseline or any(hit(b, cls, rect) for b in pool))
        if extras is not None:
            extra = extras[k]['extra']
            check(strong == extras[k]['strong'] and extra['weak10'] == picks['weak10'], 'replay drift')
            picks['union10'] = extra['union10']
            if not any(b[0] == 39 for b in strong) and picks['weak10'] is None:
                costs['crops'] += 1
                costs['crop_candidates'] += int(picks['union10'] is not None)
                costs['crop_gains'] += int(not baseline and hit(picks['union10'], cls, rect))
        for mode, candidate in picks.items():
            ok = baseline or hit(candidate, cls, rect)
            events[mode].append((e, i, phases[k], ok, candidate is not None,
                                 ok and not baseline, succeeds and not ok, ok and not succeeds))

    result = dict(aggregate={m: summary(seq) for m, seq in events.items()}, by_episode={},
                  by_phase={}, oracle_pool_hits=sum(upper.values()))
    if extras is not None:
        result['conditional_crop'] = dict(costs)
    for e, meta in episodes.items():
        part = {m: summary(r for r in seq if r[0] == e) for m, seq in events.items()}
        result['by_episode'][e] = dict(category=meta['category'], oracle_pool_hits=upper[e], modes=part)
    for phase in sorted(set(phases.values())):
        result['by_phase'][phase] = {m: summary(r for r in seq if r[2] == phase) for m, seq in events.items()}
    return result


def labelled(folder):
    episodes, lookup, truth, info = load_source(folder)
    phases = {}
    for line in (folder/'boxes.jsonl').read_bytes().splitlines():
        row = decode(line)
        check(row['quality'] == 'Primary' and row['phase'].strip(), 'missing phase or Primary')
        phases[row['episode_id'], row['frame_id']] = row['phase']
    check(info['frames'] == len(truth) == len(phases), 'missing frames')
    return episodes, lookup, truth, phases, info


def train(root):
    frozen = decode((FROZEN/'j04.json').read_bytes())
    old = decode((FROZEN/'j04-bottle.json').read_bytes())
    videos, episodes, truth, phases = {}, {}, {}, {}
    for split in ('pilot', 'confirm'):
        e, v, t, p, info = labelled(root/split)
        check(all(frozen['sources'][split][key] == val for key, val in info.items()), 'changed fit data')
        check(not (videos.keys() & v.keys() or episodes.keys() & e.keys()), 'duplicate source')
        videos.update(v)
        episodes.update(e)
        truth.update(t)
        phases.update(p)
    result = {}
    for side, folder in [('host', 'host_scalar'), ('jetson', 'jetson')]:
        full = root/folder/'rtm'
        meta, rows = read(full, 'rtm', videos, episodes)
        check(meta['sha256'] == frozen['runs'][side]['rtm']['sha256'], 'changed detections')
        extras, _, center = replay(full, root/folder/'center', videos)
        check(center['sha256'] == old[side]['center']['sha256'] and
              fingerprint(extras, videos) == old[side]['replay'], 'changed center proposals')
        if side == 'host':
            check(meta['model'] == MODEL, 'detector mismatch')
            result['model'] = fit(rows, episodes, truth)
        result[side] = evaluate(rows, episodes, truth, phases, result['model'], extras)
    return result


def class_breakdown(results):
    """Disjoint miss reasons. Candidate pool includes the strong detections."""
    grouped = {}
    for category in sorted({ep['category'] for ep in results['by_episode'].values()}):
        clips = [ep for ep in results['by_episode'].values() if ep['category'] == category]
        n = sum(ep['modes']['base']['frames'] for ep in clips)
        upper = sum(ep['oracle_pool_hits'] for ep in clips)
        counts = {mode: sum(ep['modes'][mode]['hits'] for ep in clips)
                  for mode in results['aggregate']}
        grouped[category] = dict(episodes=len(clips), frames=n, hits=counts, pool_misses=n-upper,
                                 score_missed_available=upper-counts['score'],
                                 ranked_missed_available=upper-counts['ranked'])
    return grouped


def validate(root, probe, weights):
    from j04_host_data import verify
    e, v, t, p, info = labelled(root)
    verify(e, info)
    meta, rows = read(probe, 'rtm', v, e)
    check(meta['model'] == MODEL and meta['backend'] == 'ORT CUDA'
          and meta['first_frame_kernels'].get('CUDAExecutionProvider', 0) > 0, 'wrong model or backend')
    raw = weights.read_bytes()
    results = evaluate(rows, e, t, p, decode(raw)['model'])
    return dict(fit_sha256=sha(raw), data=info, run=meta, results=results,
                by_class=class_breakdown(results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest='task', required=True)
    tasks.add_parser('fit')
    test = tasks.add_parser('validate')
    test.add_argument('--probe', type=Path, required=True)
    test.add_argument('--weights', type=Path, required=True)
    for sub in tasks.choices.values():
        sub.add_argument('--root', type=Path, required=True)
        sub.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = train(args.root) if args.task == 'fit' else validate(args.root, args.probe, args.weights)
    save(args.out, report)
