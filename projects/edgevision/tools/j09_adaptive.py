"""Offline J09 scheduling on the five longest J13 clips. No camera or actuator."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

from j13_flow import Tracker, check, digest, index, iou, stamp


LIMITS = dict(max_skips=2, scene_mean=12, max_motion_px=12, fb_px=1.5, inliers=4)
CUP_BOTTLE = {39, 41}


def gate(plan, tracks, skipped, last):
    # Offline admission: a just-decoded file frame, no producer queue or camera.
    stable = bool(tracks) and all(t['confirmed'] for t in tracks)
    reason = 'last' if last else 'periodic' if skipped >= LIMITS['max_skips'] else 'unstable'
    policy = plan(dict(video_nodes=['offline_clip']), age_ms=0, backlog=0,
                  tracking=stable, uncertain=last or skipped >= LIMITS['max_skips'])
    return 'track' if policy['vision'] == 'track' else reason


def transport(cv, np, old, new, tracks):
    if cv.mean(cv.absdiff(old, new))[0] > LIMITS['scene_mean']:
        return None, 'scene'
    # Nine interior points per box in one batched pyramidal LK call.
    boxes = np.array([t['box'] for t in tracks], np.float32)
    grid = np.array([(x, y) for x in (.25, .5, .75) for y in (.25, .5, .75)], np.float32)
    p = (boxes[:, None, :2] + grid*(boxes[:, None, 2:]-boxes[:, None, :2])).reshape(-1, 1, 2)
    try:
        q, good, err = cv.calcOpticalFlowPyrLK(old, new, p, None, winSize=(15, 15), maxLevel=2)
        if q is None or not np.isfinite(q).all():
            return None, 'flow'
        back, valid, _ = cv.calcOpticalFlowPyrLK(new, old, q, None, winSize=(15, 15), maxLevel=2)
    except cv.error:
        return None, 'flow'
    if back is None:
        return None, 'flow'
    ok = ((good == 1) & (valid == 1) & (err < 20)
          & (np.linalg.norm(back-p, axis=2) <= LIMITS['fb_px']))
    moved = []
    for t, shifts, keep in zip(tracks, (q-p).reshape(-1, 9, 2), ok.reshape(-1, 9)):
        if keep.sum() < LIMITS['inliers']:
            return None, 'flow'
        d = np.median(shifts[keep], axis=0)
        if (np.linalg.norm(d) > LIMITS['max_motion_px'] or
                np.sum(np.linalg.norm(shifts[keep]-d, axis=1) <= 2) < LIMITS['inliers']):
            return None, 'motion'
        x, y, u, v = t['box']
        dx, dy = map(float, d)
        if not (0 <= x+dx < u+dx <= 320 and 0 <= y+dy < v+dy <= 192):
            return None, 'border'
        moved.append(dict(t, box=[x+dx, y+dy, u+dx, v+dy]))
    return moved, 'track'


def trial(clips, infer, plan, warmup=False):
    import cv2
    import numpy as np
    from yolo_reference import letterbox, decode

    causes, result = Counter(), {}
    start = time.monotonic()
    for key, (path, n) in clips.items():
        tracker, tracks, old, skipped = Tracker(), [], None, 0
        cap = cv2.VideoCapture(str(path))
        try:
            check(cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-10) < .01, 'decoder')
            for i in range(n):
                ok, frame = cap.read()
                check(ok and frame.shape == (192, 320, 3), 'frame')
                reason = 'full'
                if plan is not None:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    reason = gate(plan, tracks, skipped, i == n-1)
                    if reason == 'track':
                        tracks, reason = transport(cv2, np, old, gray, tracks)
                    old = gray
                if reason == 'track':
                    skipped += 1
                else:
                    x, geom = letterbox(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    ds = decode(infer(x[None].astype(np.float32)/np.float32(255)), geom)
                    tracks = tracker.step(i, [d for d in ds if d[5] > d[3] and d[6] > d[4]])
                    skipped = 0
                causes[reason] += 1
                result[key, i] = (reason, [(t['class_id'], t['box']) for t in tracks])
                if warmup and i == 4:
                    return
            check(not cap.read()[0], 'extra frame')
        finally:
            cap.release()
    elapsed = time.monotonic()-start
    return result, dict(seconds=elapsed, fps=len(result)/elapsed, frames=len(result),
                        detections=len(result)-causes['track'], skipped=causes['track'], reasons=causes)


def match(ref, pred):
    pairs = [(-iou(a, b), i, j) for i, (c, a) in enumerate(ref)
             for j, (d, b) in enumerate(pred) if c == d]
    left, right = set(), set()
    for neg, i, j in sorted(pairs):
        if neg <= -.5 and i not in left and j not in right:
            left.add(i)
            right.add(j)
    return len(left)


def score(refs, observed):
    check(refs.keys() == observed.keys(), 'frame mismatch')
    scores = {}
    for label, subset, only_skips in [('all', None, False), ('cup_bottle', CUP_BOTTLE, False),
                                      ('skipped', None, True), ('skipped_cup_bottle', CUP_BOTTLE, True)]:
        refs_n = pred_n = matches = frames = 0
        for key, (reason, pred) in observed.items():
            if only_skips and reason != 'track':
                continue
            ref = refs[key]
            if subset:
                ref, pred = ([r for r in rows if r[0] in subset] for rows in (ref, pred))
            frames += 1
            refs_n += len(ref)
            pred_n += len(pred)
            matches += match(ref, pred)
        scores[label] = dict(frames=frames, reference_boxes=refs_n, predicted_boxes=pred_n, matched=matches,
                             matched_over_reference=matches/refs_n if refs_n else None,
                             matched_over_predicted=matches/pred_n if pred_n else None)
    return scores


def run(args):
    import cv2
    from edgevision_agent import diag_policy
    from j01_ptq_eval import predict

    det = args.det
    summary = json.loads((det/'summary.json').read_bytes())
    mapping = det/'mapping.json'
    check(digest(mapping) == summary['mapping_sha256'] and digest(args.engine) == summary['engine_sha256'],
          'wrong mapping or engine')
    videos, _ = index(json.loads(mapping.read_bytes()))
    keys = sorted(videos, key=lambda k: (-videos[k]['frames'], k))[:5]
    clips = {k: (args.clips/(k+'.mp4'), videos[k]['frames']) for k in keys}
    for k, (path, _) in clips.items():
        check(digest(path) == k, 'video hash')
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    with predict(args.engine) as infer:
        trial(clips, infer, None, warmup=True)
        full, base = trial(clips, infer, None)
        print('full', base, flush=True)
        adaptive, scheduled = trial(clips, infer, diag_policy.plan)
    # No reference boxes are available to either trial.
    path = det/'tracks.jsonl'
    check(digest(path) == summary['tracks_sha256'], 'wrong reference')
    refs = {}
    with path.open('rb') as f:
        for line in f:
            row = json.loads(line)
            k, i = row['session'], row['frame_id']
            if k in clips:
                check((k, i) not in refs and row['generation'] == 1 and row['t_ns'] == stamp(videos[k], i),
                      'reference timeline')
                refs[k, i] = [(t['class_id'], t['box']) for t in row['tracks']]
    base['agreement'] = score(refs, full)
    scheduled['agreement'] = score(refs, adaptive)
    report = dict(selection='longest five by decoded count, ties by ascending video SHA256',
                  clip_frames=[n for _, n in clips.values()], limits=LIMITS, warmup_frames=5,
                  full=base, adaptive=scheduled, skip_fraction=scheduled['skipped']/base['frames'],
                  speedup=base['seconds']/scheduled['seconds'], opencv=cv2.__version__,
                  mapping_sha256=summary['mapping_sha256'], engine_sha256=summary['engine_sha256'],
                  tracks_sha256=summary['tracks_sha256'], code_sha256=digest(Path(__file__)),
                  policy_sha256=digest(Path(diag_policy.__file__)),
                  note='Single offline pass per arm, full first. Includes decode through tracking. '
                       'Greedy same-class IoU >= 0.5 against full detections, not ground truth.')
    data = json.dumps(report, indent=2, allow_nan=False)
    (args.out/'summary.json').write_text(data+'\n', encoding='utf8')
    print(data)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ('det', 'clips', 'engine', 'out'):
        cli.add_argument('--'+field, required=True, type=Path)
    run(cli.parse_args())
