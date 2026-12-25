#!/usr/bin/env python3
"""J05 replay, synthetic scenarios, real-output adapter and TCN trainer.

  replay     frames.jsonl -> events.jsonl + rejects.jsonl
  synthetic  run all fixture scenarios (plus late/duplicate/session-change) and compare expectations
  adapt      combine J03 hand records and J04 instances of one image into a J05 frame
  train      causal TCN with a group-held-out split; refuses data without >= 2 groups

Training data: one JSON per line {"group": person/session/object id, "frames": [...],
"hand_id": str, "track_id": int, "labels": [label per frame]}.
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'perception'))
from edgevision_perception.interaction import InteractionMachine, replay
from edgevision_perception.scenarios import FPS, scenarios
from yolo_reference import save, sha


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))


def stream_checks():
    """Late, duplicate and session-change handling on top of pick_and_place."""
    frames = scenarios()['pick_and_place'][0]
    results = {}
    shuffled = frames[:40] + [frames[10], frames[39]] + frames[40:]
    events, rejects = replay(shuffled)
    results['late_and_duplicate'] = {'rejects': [r['reason'] for r in rejects],
                                     'events_match_clean_run': [e['kind'] for e in events] ==
                                     [e['kind'] for e in replay(frames)[0]]}
    changed = [dict(f, generation=2) if f['frame_id'] > 45 else f for f in frames]
    events, _ = replay(changed)
    results['session_change'] = [(e['kind'], e['reason']) for e in events]
    machine = InteractionMachine()
    all_events = []
    for frame in frames:
        all_events += machine.step(frame)[0]
        all_events += machine.step(frame)[0]  # resubmission must not create events
    ids = [e['event_id'] for e in all_events]
    results['resubmitted_frames'] = {'events': len(all_events), 'unique_ids': len(set(ids))}
    return results


def run_synthetic(args):
    args.out.mkdir(parents=True, exist_ok=False)
    table = {}
    for name, (frames, expected) in scenarios().items():
        events, rejects = replay(frames)
        got = [(e['kind'], e['reason']) for e in events]
        table[name] = {'expected': expected, 'got': got, 'pass': got == expected, 'rejects': len(rejects),
                       'frames': len(frames)}
        write_jsonl(args.out / f'{name}.frames.jsonl', frames)
        write_jsonl(args.out / f'{name}.events.jsonl', events)
    checks = stream_checks()
    stream_ok = checks['late_and_duplicate']['rejects'] == ['LATE_FRAME', 'DUPLICATE_FRAME'] and \
        checks['late_and_duplicate']['events_match_clean_run'] and \
        ('UNKNOWN', 'SESSION_CHANGED') in checks['session_change'] and \
        checks['resubmitted_frames']['events'] == checks['resubmitted_frames']['unique_ids'] == 5
    report = {'kind': 'synthetic fixtures; not perception accuracy', 'fps': FPS, 'scenarios': table,
              'stream_checks': checks, 'passed': sum(v['pass'] for v in table.values()), 'total': len(table),
              'stream_checks_pass': stream_ok}
    save(args.out / 'report.json', report)
    for name, row in table.items():
        print(f"{'PASS' if row['pass'] else 'FAIL'} {name}: {row['got']}")
    print(f"scenarios {report['passed']}/{report['total']} stream_checks={'PASS' if stream_ok else 'FAIL'}")
    raise SystemExit(0 if report['passed'] == report['total'] and stream_ok else 1)


def adapt(args):
    """Static association on real J03 + J04 outputs of the same still image (no temporal claim)."""
    from edgevision_perception.interaction import hand_geometry, hand_object_distance
    from edgevision_perception.tracking import contact_anchor
    hands = [r for r in map(json.loads, args.hands.read_text().splitlines())
             if r['source']['image_id'] == args.image_id]
    instances = [d for d in json.loads(args.instances.read_text())[str(args.image_id)] if d['score'] >= 0.3]
    frame = {'session': f'still-{args.image_id}', 'generation': 1, 'frame_id': 1, 't_s': 0.0,
             'hands': [{'hand_id': f"h{r['hand_index']}", 'points': [k[:2] for k in r['keypoints']],
                        'valid': r['valid']} for r in hands],
             'objects': [{'track_id': n + 1, 'class_id': d['class_id'], 'box': d['box'], 'visible': True,
                          'conflicted': False, 'anchor_px': contact_anchor(box=d['box'])}
                         for n, d in enumerate(instances) if d['class_id'] != 0]}
    pairs = []
    for hand in frame['hands']:
        geometry = hand_geometry(hand, 5)
        if geometry is None:
            pairs.append({'hand_id': hand['hand_id'], 'status': 'UNKNOWN', 'reason': 'TOO_FEW_VALID_POINTS',
                          'valid_points': sum(hand['valid'])})
            continue
        ranked = sorted((round(hand_object_distance(geometry, o), 3), o['track_id'], o['class_id'])
                        for o in frame['objects'])
        pairs.append({'hand_id': hand['hand_id'], 'nearest': ranked[:3],
                      'status': 'CANDIDATE' if ranked and ranked[0][0] <= 0.5 else 'NO_NEAR_OBJECT'})
    args.out.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.out / 'frames.jsonl', [frame])
    result = {'image_id': args.image_id, 'hands': len(hands), 'objects': len(frame['objects']), 'association': pairs,
              'note': 'single still image: spatial candidates only, no interaction event can be claimed',
              'inputs': {'hands_sha256': sha(args.hands), 'instances_sha256': sha(args.instances)}}
    save(args.out / 'association.json', result)
    print(json.dumps(result, indent=2))


def train(args):
    import torch
    from edgevision_perception.tcn import LABELS, CausalTCN, features
    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line]
    groups = sorted({r['group'] for r in rows})
    holdout = set(args.holdout_groups or groups[-max(1, len(groups) // 4):])
    if len(groups) < 2 or not holdout < set(groups):
        raise SystemExit('NEED_AT_LEAST_TWO_GROUPS_AND_A_PROPER_HOLDOUT')
    torch.manual_seed(1225)

    def tensors(selected):
        out = []
        for r in selected:
            if len(r['labels']) != len(r['frames']):
                raise ValueError('LABEL_LENGTH_MISMATCH')
            out.append((features(r['frames'], r['hand_id'], r['track_id']),
                        torch.tensor([LABELS.index(v) for v in r['labels']])))
        return out
    train_set = tensors([r for r in rows if r['group'] not in holdout])
    test_set = tensors([r for r in rows if r['group'] in holdout])
    model = CausalTCN()
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-2)
    for epoch in range(args.epochs):
        total = 0.0
        for x, y in train_set:
            loss = torch.nn.functional.cross_entropy(model(x[None])[0], y)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += float(loss.detach())
        if epoch == 0 or epoch == args.epochs - 1:
            print(f'epoch {epoch + 1} loss {total / len(train_set):.4f}')
    model.eval()
    with torch.no_grad():
        correct = sum(int((model(x[None])[0].argmax(1) == y).sum()) for x, y in test_set)
    frames_total = sum(len(y) for _, y in test_set)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), args.out / 'tcn.pt')
    report = {'data': str(args.data), 'data_sha256': sha(args.data), 'groups': groups, 'holdout': sorted(holdout),
              'train_sequences': len(train_set), 'test_sequences': len(test_set),
              'holdout_frame_accuracy': correct / frames_total, 'receptive_field_frames': model.receptive_field,
              'warning': args.label_note}
    save(args.out / 'report.json', report)
    print(json.dumps(report, indent=2))


def make_smoke_data(path):
    """Synthetic sequences labelled by the scripted phases: exercises the pipeline only."""
    import random
    from edgevision_perception.scenarios import _pick_and_place
    random.seed(1225)
    rows = []
    for group in range(6):
        dest = (300 + random.randint(-40, 60), 200 + random.randint(-30, 30))
        frames = _pick_and_place(dest=dest)
        labels = []
        for f in frames:
            t = f['t_s']
            labels.append('approach' if t < 1.0 else 'grasp' if t < 1.6 else 'move' if t < 2.6 else
                          'place' if t < 3.4 else 'withdraw' if t < 4.0 else 'idle')
        rows.append({'group': f'synthetic-{group}', 'frames': frames, 'hand_id': 'h1', 'track_id': 1,
                     'labels': labels})
    write_jsonl(path, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='step', required=True)
    p = sub.add_parser('replay')
    p.add_argument('--input', type=pathlib.Path, required=True)
    p.add_argument('--out', type=pathlib.Path, required=True)
    p = sub.add_parser('synthetic')
    p.add_argument('--out', type=pathlib.Path, required=True)
    p = sub.add_parser('adapt')
    p.add_argument('--hands', type=pathlib.Path, required=True)
    p.add_argument('--instances', type=pathlib.Path, required=True)
    p.add_argument('--image-id', type=int, required=True)
    p.add_argument('--out', type=pathlib.Path, required=True)
    p = sub.add_parser('train')
    p.add_argument('--data', type=pathlib.Path, help='labelled JSONL; omit with --smoke')
    p.add_argument('--smoke', action='store_true', help='generate synthetic data to check the pipeline')
    p.add_argument('--holdout-groups', nargs='*')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--label-note', default='labels as provided')
    p.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    if args.step == 'replay':
        frames = [json.loads(line) for line in args.input.read_text().splitlines() if line]
        events, rejects = replay(frames)
        args.out.mkdir(parents=True, exist_ok=False)
        write_jsonl(args.out / 'events.jsonl', events)
        write_jsonl(args.out / 'rejects.jsonl', rejects)
        print(f'frames={len(frames)} events={len(events)} rejects={len(rejects)}')
    elif args.step == 'synthetic':
        run_synthetic(args)
    elif args.step == 'adapt':
        adapt(args)
    else:
        if args.smoke:
            args.data = args.out.parent / f'{args.out.name}-smoke-data.jsonl'
            args.data.parent.mkdir(parents=True, exist_ok=True)
            make_smoke_data(args.data)
            args.label_note = 'SYNTHETIC SMOKE DATA: pipeline check only, no training effect claimed'
        if not args.data:
            raise SystemExit('NEED --data or --smoke')
        train(args)


if __name__ == '__main__':
    main()
