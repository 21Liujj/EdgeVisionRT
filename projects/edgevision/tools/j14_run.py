#!/usr/bin/env python3
"""Compose the EdgeVisionRT offline workcell checks. See docs/j14-replay.md."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

TOOLS = Path(__file__).resolve().parent


def check(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False, ensure_ascii=False)
        f.write('\n')


def artifacts(root):
    return {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob('*'))
            if p.is_file() and p != root/'manifest.json'}


def verify(root):
    """Integrity and binding, not an authenticity or physical-device claim."""
    m = read(root/'manifest.json')
    check(type(m['schema']) is int and m['schema'] == 1 and m['mode'] == 'OFFLINE_REPLAY'
          and m['state'] in ('COMPLETE', 'DEGRADED') and m['device_alignment'] == 'INDEPENDENT_LOG_ONLY',
          'incomplete run')
    actual = artifacts(root)
    changed = [k for k in set(actual) | set(m['files']) if actual.get(k) != m['files'].get(k)]
    check(not changed, f'output mismatch {sorted(changed)[:5]}')
    task = read(root/'task/decision.json')
    for src in ('tracks.jsonl', 'events.jsonl'):
        check(read(root/'clearance.json')['input_sha256'][src] == actual['vision/' + src],
              f'J05 binding mismatch {src}')
    check(task['input_sha256']['tracks.jsonl'] == actual['vision/tracks.jsonl'] and
          task['input_sha256']['clearance.json'] == actual['clearance.json'], 'task binding mismatch')
    check(m['task'] == {k: task[k] for k in ('status', 'reason')}, 'decision mismatch')
    vision = read(root/'vision/summary.json')
    check(all(type(x) is int for x in (m['frames'], m['events'], vision['frames_in'], vision['accepted']))
          and vision['frames_in'] == vision['accepted'] == m['frames'] > 0, 'frame count mismatch')
    for stream, count in (('tracks', m['frames']), ('events', m['events'])):
        with (root/'vision'/(stream+'.jsonl')).open('rb') as fp:
            check(sum(1 for _ in fp) == count, f'{stream} row count mismatch')
    if 'ros-verify.json' in actual:
        verify_bag(read(root/'ros-verify.json'), m['frames'], m['events'])
    return m


def verify_bag(report, frames, events):
    counts = report['counts']
    check(isinstance(counts, dict) and set(counts) <= {'perception', 'events', 'decision'}
          and all(type(x) is int for x in (frames, events, report['total'], *counts.values()))
          and frames > 0 and events >= 0 and report.get('is_replay') is True and report.get('mode') == 'verify'
          and report.get('storage') == 'mcap' and counts.get('perception') == frames
          and counts.get('events', 0) == events and counts.get('decision') == 1
          and report['total'] == frames + events + 1, 'MCAP counts or format mismatch')


def ground_manifest(frame, image, now):
    candidates = [{'track_id': t['track_id'], 'box': t['box']} for t in frame['tracks']
                  if t['confirmed'] and t['visible'] and t['identity'] == 'known' and not t['conflicted']]
    return dict(session=frame['session'], generation=frame['generation'], frame_id=frame['frame_id'],
                candidates=candidates, image_sha256=digest(image), expires_unix_ms=now + 180000)


def decide_instruction(instruction, result, binding):
    """The model may resolve an explicitly empty target, never replace a human label."""
    if instruction.get('cancelled', False) is not False or instruction.get('target_candidates') != []:
        return instruction
    chosen = result.get('selection')
    expected = {k: v for k, v in binding.items() if k != 'candidates'}
    echoed = result.get('binding')
    if (type(chosen) is int and chosen in [x['track_id'] for x in binding['candidates'] if type(x['track_id']) is int]
            and type(result.get('exit_code')) is int
            and result.get('reason') == 'MODEL_SELECTION' and result.get('exit_code') == 0
            and isinstance(instruction.get('query'), str) and instruction['query'].strip()
            and type(instruction.get('generation')) is int and type(instruction.get('first_frame')) is int
            and instruction.get('session') == binding['session']
            and instruction.get('generation') == binding['generation']
            and instruction.get('first_frame') == binding['frame_id']
            and instruction.get('query') == result.get('query')
            and echoed == expected and all(type(echoed[k]) is type(v) for k, v in expected.items())
            and time.time_ns() // 1000000 < binding['expires_unix_ms']):
        return {**instruction, 'target_candidates': [chosen]}
    return instruction


def run(a):
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    m = dict(schema=1, mode='OFFLINE_REPLAY', state='FAILED', started_ns=time.time_ns(),
             steps=[], inputs={}, argv=sys.argv, device_alignment='INDEPENDENT_LOG_ONLY',
             code={Path(__file__).name: digest(Path(__file__))})
    start = time.monotonic()
    py = [sys.executable, '-B']

    def source(path):
        m['inputs'][str(path.resolve())] = digest(path)
        return path

    def stage(name, args, timeout=300, recover=False):
        before = time.monotonic()
        step = dict(name=name, argv=list(map(str, args)))
        m['steps'].append(step)
        if args[0] == sys.executable:
            script = Path(args[2])
            m['code'][script.name] = digest(script)
        with (out/(name+'.log')).open('xb') as log:
            proc = subprocess.run(step['argv'], stdout=log, stderr=subprocess.STDOUT,
                                  timeout=timeout, stdin=subprocess.DEVNULL)
        step.update(rc=proc.returncode, elapsed_s=round(time.monotonic() - before, 4))
        if proc.returncode:
            if recover and proc.returncode == 2:
                step['fallback'] = 'NO_SEMANTIC_SELECTION'
            else:
                raise RuntimeError(f'{name} failed ({proc.returncode}), inspect {name}.log')
        return proc.returncode

    def tool(name, program, *args, **kw):
        return stage(name, py + [TOOLS/(program+'.py'), *args], **kw)

    try:
        images = None
        if a.images:
            images = sorted(p for p in a.images.iterdir() if p.suffix.lower() in ('.jpg', '.png'))
            check(bool(images) and a.models and a.session, 'images need --models and --session')
            source(a.models)
            cfg = read(a.models)
            model_args = []
            for name in ('assets', 'seg-engine', 'det-engine', 'wrist-pose'):
                path = Path(cfg[name]).expanduser().resolve(strict=True)
                model_args.extend(['--'+name, path])
                if path.is_file():
                    source(path)
            # This list is also the indexing contract for grounding a named frame.
            write(out/'source-images.json', [{'name': p.name, 'sha256': digest(p)} for p in images])
            tool('infer', 'j05_pipeline', 'run', '--images', a.images, '--fps', a.fps,
                 '--session', a.session, '--hand-padding', '2', '--keypoint-threshold', '0.25',
                 *model_args, '--out', out/'inference', timeout=3600)
            cache = out/'inference/frames.jsonl'
            check(read(out/'inference/summary.json')['overlay_frames'] == len(images), 'decoder count mismatch')
        else:
            cache = source(a.cache)
        vision = out/'vision'
        if a.dedup:
            tool('dedup', 'j05_mask_dedup', '--cache', cache, '--apply', '--out', out/'dedup')
            cache = out/'dedup/frames.jsonl'
        tool('replay', 'j05_pipeline', 'replay', '--cache', cache, '--out', vision)
        summary = read(vision/'summary.json')
        n = m['frames'] = summary['accepted']
        check(n and n == summary['frames_in'], 'replay has missing or rejected frames')
        with (vision/'events.jsonl').open('rb') as fp:
            m['events'] = sum(1 for _ in fp)
        if a.consumer:
            stage('consumer', [source(a.consumer.resolve()), vision/'tracks.jsonl'])
            cpp = read(out/'consumer.log')
            check(cpp['lines'] == cpp['accepted'] == n and not cpp['malformed'] and
                  not cpp['rejected'], 'incomplete C++ consumption')
        tool('clearance', 'j05_clearance', '--run', vision, '--out', out/'clearance.json')
        instr = source(a.instruction) if a.instruction else None
        if a.query:
            check(images and a.vlm and 1 <= a.frame <= n, 'grounding needs original --images, --vlm and valid --frame')
            with (vision/'tracks.jsonl').open() as fp:
                frame = next(json.loads(s) for i, s in enumerate(fp, 1) if i == a.frame)
            check(frame['frame_id'] == a.frame and frame['session'] == a.session, 'frame identity mismatch')
            img = images[a.frame - 1]
            binding = ground_manifest(frame, img, time.time_ns() // 1000000)
            check(binding['image_sha256'] == read(out/'source-images.json')[a.frame - 1]['sha256'],
                  'grounding source changed')
            write(out/'snapshot.json', binding)
            config = read(source(a.vlm))
            opts = []
            for k in ('binary','llm','visual','plugin'):
                opts.extend(['--'+k, Path(config[k]).expanduser()])
            tool('semantic', 'j10_grounding', *opts, '--image', img, '--manifest', out/'snapshot.json',
                 '--query', a.query, '--expect', a.session, frame['generation'], a.frame,
                 '--out', out/'ground', '--min-available-mib', '4350', recover=True)
            result = read(out/'ground/result.json')
            m['semantic'] = {k: result[k] for k in ('selection','reason')}
            if instr:
                resolved = decide_instruction(read(instr), dict(result, query=a.query), binding)
                write(out/'resolved-instruction.json', resolved)
                instr = out/'resolved-instruction.json'
        extra = ['--instruction', instr] if instr else []
        if a.calibration or a.intrinsics:
            check(a.calibration and a.intrinsics, 'need desk and intrinsics together')
            extra.extend(['--calibration', source(a.calibration), '--intrinsics', source(a.intrinsics)])
        tool('judge', 'j11_replay', '--tracks', vision/'tracks.jsonl', '--clearance', out/'clearance.json',
             '--out', out/'task', *extra)
        decision = out/'task/decision.json'
        task = read(decision)
        m['task'] = {k: task[k] for k in ('status', 'reason')}
        if a.device_log:
            tool('uart', 'j06_serial', 'audit', '--log', source(a.device_log), '--out', out/'device')
        if a.mcap:
            for action in ('record', 'verify'):
                label = 'ros-' + action
                stage(label, ['ros2', 'run', 'edgevision_replay', 'j07_replay', action, '--run', vision,
                              '--decision', decision, '--bag', out/'bag', '--storage', 'mcap'])
                lines = (out/(label+'.log')).read_text().splitlines()
                result = json.loads(next(x for x in reversed(lines) if x.startswith('{')))
                write(out/(label+'.json'), result)
            verify_bag(result, n, m['events'])
        if a.viewer_video:
            tool('viewer', 'j14_viewer', '--run', out, '--video', source(a.viewer_video),
                 '--out', out/'EdgeVisionRT.html')
        for name, checksum in m['inputs'].items():
            check(digest(Path(name)) == checksum, f'input changed: {name}')
        m['files'] = artifacts(out)
        m['state'] = 'DEGRADED' if any('fallback' in s for s in m['steps']) else 'COMPLETE'
    except Exception as error:
        m['error'] = str(error)
        raise
    finally:
        m.update(finished_ns=time.time_ns(), elapsed_s=round(time.monotonic()-start, 4))
        write(out/'manifest.json', m)
    return verify(out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(required=True, dest='mode')
    sub.add_parser('verify').add_argument('directory', type=Path)
    p = sub.add_parser('run')
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--images', type=Path)
    src.add_argument('--cache', type=Path)
    for k in ('models', 'consumer', 'instruction', 'intrinsics', 'calibration', 'device-log',
              'vlm', 'viewer-video', 'out'):
        p.add_argument('--'+k, type=Path, required=(k == 'out'))
    p.add_argument('--fps', type=float, default=30)
    p.add_argument('--session')
    p.add_argument('--frame', type=int, default=1)
    p.add_argument('--query')
    p.add_argument('--dedup', action='store_true')
    p.add_argument('--mcap', action='store_true')
    a = cli.parse_args()
    try:
        report = run(a) if a.mode == 'run' else verify(a.directory)
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.TimeoutExpired) as exc:
        cli.error(str(exc))
    print(json.dumps({k: report[k] for k in ('mode', 'state', 'frames', 'events', 'task', 'elapsed_s')}))
    return 0 if report['state'] == 'COMPLETE' else 2


if __name__ == '__main__':
    sys.exit(main())
