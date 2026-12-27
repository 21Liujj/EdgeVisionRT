"""Run frozen, registered RGB-D inputs through the J09 object_depth profile."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter_ns as now

import cv2

from j09_board import board, Scheduler
from j12_map import Pair
from j12_rgbd import run, digest


def inputs(root, source):
    for item in source['measurements']:
        i = item['frame_id']
        ext = 'png' if 'color_us' in item else 'jpg'
        raw = cv2.imread(str(root/f'depth/{i:05d}.png'), cv2.IMREAD_UNCHANGED)
        bgr = cv2.imread(str(root/f'color/{i:05d}.{ext}'), cv2.IMREAD_COLOR)
        pair = Pair(raw, i, source['scale_units_per_m'], True,
                    item.get('color_us'), item.get('depth_us'), 'color_us' not in item)
        yield bgr, pair


def evaluate(root, engine, lib):
    cv2.setNumThreads(1)
    source = run(root)
    frames, durations = [], []
    with board('object_depth', engine, lib, {}) as runner:
        warm, _ = next(inputs(root, source))
        for _ in range(4):
            runner.detect(warm)
        plan = Scheduler(runner.periods, 'burst', 30, dict.fromkeys(runner.periods, 0))
        for bgr, pair in inputs(root, source):
            i = pair.frame_id
            result, trace = runner.step(plan, bgr, i, now(), pair)
            row = result['depth']
            if not row['valid'] or any(
                    v != source['measurements'][i][k] for k, v in row['center'].items()):
                raise ValueError('center measurement changed')
            row['map_sha256'] = hashlib.sha256(row.pop('map_m')).hexdigest()
            row['detections'] = len(result['detect'])
            row['duration_us'] = {t:(end-begin)/1000 for t, _, _, begin, end, _, _ in trace}
            durations.append(row['duration_us']['depth'])
            frames.append(row)
    targets = [r for f in frames for r in f['targets']]
    summary = dict(frames=len(frames), detections=sum(f['detections'] for f in frames),
                   targets=len(targets), valid_targets=sum(t['valid'] for t in targets),
                   depth_step_p95_ms=sorted(durations)[math.ceil(.95*len(frames))-1]/1000)
    return dict(source_sha256=source['sample_sha256'], engine_sha256=digest(engine),
                lib_sha256=digest(lib), frames=frames, summary=summary,
                note='Optical-axis metres. Inner half of same-frame boxes. No detection or range truth. '
                     'Depth step includes surface and all ROI queries, excludes IO, inference and hashing.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for opt in ('root', 'engine', 'lib', 'out'):
        cli.add_argument('--'+opt, type=Path, required=True)
    args = cli.parse_args()
    report = evaluate(args.root, args.engine, args.lib)
    with args.out.open('x') as f:
        f.write(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report['summary']))
