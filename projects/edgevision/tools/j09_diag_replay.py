"""30 Hz paced J01 replay under J09 diagnostics. All frames retained, no device writes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import subprocess
import time

from j13_flow import index, digest, check


def summarize(times):
    return dict(p50=round(statistics.median(times), 3),
                p99=round(sorted(times)[(99*len(times)+99)//100-1], 3), max=round(max(times), 3))


def query(agent, qwen):
    start = time.monotonic()
    command = [str(agent), 'ask', 'INT8 为什么没上线', '--json']
    if qwen:
        command.append('--qwen')
    row = json.loads(subprocess.check_output(command, timeout=55))
    check(row['tool'] == 'search_docs' and 'j01-ptq.md L5' in row['answer'], 'query')
    return dict(wall_ms=round((time.monotonic()-start)*1000, 2),
                model=row.get('inference'), fallback=row.get('fallback'))


def trial(clip, infer, agent, mode, n, power=False):
    import cv2
    import numpy as np
    from yolo_reference import letterbox, decode
    cap = cv2.VideoCapture(str(clip))
    due, end, jobs, boxes = [], [], [], []
    with ThreadPoolExecutor(max_workers=2 if power else 1) as pool:
        try:
            if power:
                import j09_power
            t0 = time.monotonic_ns() + 100_000_000
            duration = n*1_000_000_000//30
            if power:
                monitor = j09_power.start_monitor(pool, t0, duration)
            for i in range(n):
                expected = t0 + (i*1_000_000_000)//30
                time.sleep(max(0, (expected-time.monotonic_ns())/1e9))
                if (mode == 'cpu' and i % 30 == 0) or (mode == 'qwen' and i == 60):
                    jobs.append(pool.submit(query, agent, mode == 'qwen'))
                ok, frame = cap.read()
                check(ok, 'truncated')
                x, geom = letterbox(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                detections = decode(infer(x[None].astype(np.float32)/np.float32(255)), geom)
                boxes.append(len(detections))
                due.append(expected)
                end.append(time.monotonic_ns())
        finally:
            cap.release()
        results = [job.result() for job in jobs]
    age = [(b-a)/1e6 for a, b in zip(due, end)]
    on_time = sum(t <= 1000/30 for t in age)
    rail = j09_power.integrate(monitor.result(), duration, on_time) if power else None
    return dict(mode=mode, frames=n, total_boxes=sum(boxes), on_time=on_time,
                power=rail,
                on_time_fps=round(30*on_time/n, 3), age_ms=summarize(age),
                max_gap_ms=round(max(b-a for a, b in zip(end, end[1:]))/1e6, 3), queries=results,
                age_trace_ms=[round(a, 3) for a in age])


def run(args):
    import cv2
    from j01_ptq_eval import predict
    cv2.setNumThreads(1)
    clips, _ = index(json.loads(args.mapping.read_bytes()))
    key = max(clips, key=lambda k: clips[k]['frames'])
    check(360 <= args.frames <= clips[key]['frames'], 'frame count')
    clip = args.clips/(key+'.mp4')
    check(digest(clip) == key, 'video hash')
    args.out.mkdir(parents=True, exist_ok=False)
    with predict(args.engine) as infer:
        trial(clip, infer, args.agent, 'warmup', 30)
        for mode in ['idle', 'cpu', 'qwen', 'recovery']:
            r = trial(clip, infer, args.agent, mode, args.frames, args.power)
            r.update(video_sha256=key, engine_sha256=digest(args.engine))
            (args.out/(mode+'.json')).write_text(json.dumps(r, indent=2), encoding='utf8')
            print({k: v for k, v in r.items() if k not in ('age_trace_ms','queries','power')},
                  r['queries'][:1], (r['power'] or {}).get('mean_w'), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for field in ('engine', 'agent', 'mapping', 'clips', 'out'):
        ap.add_argument('--'+field, type=Path, required=True)
    ap.add_argument('--frames', type=int, default=450)
    ap.add_argument('--power', action='store_true', help='sample the Jetson module VDD_IN rail')
    run(ap.parse_args())
