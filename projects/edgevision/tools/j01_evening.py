#!/usr/bin/env python3
"""J01 evening pipeline: preflight, reviewed captures, frozen 28-image set, TensorRT, 5070 kit, USB.

usage: j01_evening.py --run RUN_DIR [--base J01_R1_DIR] STEP ...
  preflight                 check files, hashes and device without opening the camera
  capture SCENE             3 frames into RUN/formal, plus a contact sheet for review
  accept|reject SESSION_ID  review decision; only accepted sessions enter the set
  freeze                    build 12 own + 12 COCO + 4 synthetic (exactly 28)
  trt                       unchanged tensor probe + Jetson ORT CPU + comparison
  kit                       zip for the 5070, with the commands to run it
  compare-pc ZIP            compare returned 5070 results with Jetson TensorRT
  usb [SECONDS]             one online round with targets, then independent stats
Every step refuses to overwrite existing outputs.
"""
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import zipfile

import cv2
import numpy as np

from j01_dataset import SCENES
from yolo_reference import save, sha

HOME = pathlib.Path.home()
PROJECT = pathlib.Path(__file__).resolve().parents[1]
DEVICE = '/dev/v4l/by-id/usb-Generic_Web_Camera_20250708V1.000-video-index0'
COCO = HOME / 'jetson-deploy-lab/data/coco/downloads'
BASE = HOME / 'edgevision-evidence/perception/J01/J01-20261225-r1'
INFERENCE_PROBE = HOME / 'edgevision-builds/j01-r1/e/edgevision_inference_probe'
FRAMES_PER_SCENE = 3


def run(cmd, log=None, env=None):
    print('+', ' '.join(str(c) for c in cmd), flush=True)
    merged = dict(os.environ, **(env or {}))
    if log is None:
        subprocess.run([str(c) for c in cmd], check=True, env=merged)
        return
    with open(log, 'x') as stream:
        code = subprocess.run([str(c) for c in cmd], stdout=stream, stderr=subprocess.STDOUT, env=merged).returncode
    if code:
        raise SystemExit(f'FAILED exit={code}; see {log}')


def tool(name):
    return PROJECT / 'tools' / name


def state(folder):
    path = folder / 'review.json'
    return json.loads(path.read_text()) if path.exists() else {'accepted': [], 'rejected': {}}


def preflight(args):
    base = args.base
    checks = {}
    model_dir = base / 'inputs/model'
    contract = json.loads((PROJECT / 'models/yolov8n-coco.json').read_text())
    checks['onnx'] = sha(model_dir / 'yolov8n.onnx') == contract['onnx_sha256']
    checks['engine'] = sha(model_dir / 'yolov8n.onnx.1.1.100300.GPU.FP16.engine').startswith('2925e839')
    for name in ('offline/bin/edgevision_yolo_tensor_probe', 'offline/lib/libjetson-inference.so',
                 'inputs/coco-selection.json', 'inputs/m3fixed/input-manifest.json'):
        checks[name] = (base / name).is_file()
    archives = dict(line.split()[::-1] for line in (base / 'inputs/coco-archives.sha256').read_text().splitlines())
    for path, digest in archives.items():
        checks[pathlib.Path(path).name] = sha(pathlib.Path(path)) == digest
    checks['camera_node'] = os.path.exists(DEVICE)
    checks['camera_free'] = subprocess.run(['fuser', DEVICE], capture_output=True).returncode != 0
    checks['inference_probe'] = INFERENCE_PROBE.is_file()
    checks['disk_free_gb_over_5'] = shutil.disk_usage(args.run).free > 5e9
    save(args.run / 'preflight.json', checks)
    print(json.dumps(checks, indent=2))
    if not all(checks.values()):
        raise SystemExit('PREFLIGHT_FAIL')
    print('PREFLIGHT_PASS')


def capture(args):
    formal = args.run / 'formal'
    review = state(args.run)
    if any(s.startswith(f'own-{args.scene}-') for s in review['accepted']):
        raise SystemExit(f'SCENE_ALREADY_ACCEPTED {args.scene}; reject it first')
    before = set(formal.glob('*/session.json')) if formal.exists() else set()
    run([sys.executable, '-B', tool('j01_dataset.py'), 'capture', '--device', DEVICE, '--scene', args.scene,
         '--count', FRAMES_PER_SCENE, '--delay', args.delay, '--interval', args.interval, '--out', formal])
    session = (set(formal.glob('*/session.json')) - before).pop().parent
    data = json.loads((session / 'session.json').read_text())
    tiles = []
    for frame in data['frames']:
        image = cv2.imread(str(session / frame['png']))
        cv2.putText(image, f"{frame['shot']} luma={frame['mean_luma']}", (8, 24), 0, 0.7, (0, 255, 255), 2)
        tiles.append(image)
    sheet = session / 'review.jpg'
    cv2.imwrite(str(sheet), np.hstack(tiles))
    dark = [f['shot'] for f in data['frames'] if f['mean_luma'] < 40]
    print(f'SESSION {session.name}\nREVIEW_IMAGE {sheet}')
    if dark:
        print(f'WARNING dark frames {dark}; reject unless intended')


def review(args, accept):
    formal = args.run / 'formal' / args.session
    if not (formal / 'session.json').is_file():
        raise SystemExit('UNKNOWN_SESSION')
    data = state(args.run)
    scene = json.loads((formal / 'session.json').read_text())['scene']
    data['accepted'] = [s for s in data['accepted'] if s != args.session]
    data['rejected'].pop(args.session, None)
    if accept:
        if any(json.loads((args.run / 'formal' / s / 'session.json').read_text())['scene'] == scene
               for s in data['accepted']):
            raise SystemExit(f'SCENE_ALREADY_ACCEPTED {scene}')
        data['accepted'].append(args.session)
    else:
        data['rejected'][args.session] = args.reason or 'unspecified'
    save(args.run / 'review.json', data)
    print(json.dumps(data, indent=2))


def freeze(args):
    data = state(args.run)
    scenes = {json.loads((args.run / 'formal' / s / 'session.json').read_text())['scene'] for s in data['accepted']}
    if scenes != set(SCENES) or len(data['accepted']) != len(SCENES):
        raise SystemExit(f'NEED_ONE_ACCEPTED_SESSION_PER_SCENE have={sorted(scenes)}')
    out = args.run / 'set'
    run([sys.executable, '-B', tool('j01_dataset.py'), 'build', '--labels', PROJECT / 'models/coco80-labels.txt',
         '--captures', args.run / 'formal', '--sessions', args.run / 'review.json',
         '--coco-selection', args.base / 'inputs/coco-selection.json', '--coco-images', COCO / 'val2017.zip',
         '--coco-annotations', COCO / 'annotations_trainval2017.zip', '--out', out])
    records = json.loads((out / 'input-manifest.json').read_text())['records']
    old = {r['image_id']: r['u8_sha256'] for r in
           json.loads((args.base / 'inputs/set/input-manifest.json').read_text())['records']}
    unchanged = sum(old.get(r['image_id']) == r['u8_sha256'] for r in records)
    if len(records) != 28 or unchanged != 16:
        raise SystemExit(f'UNEXPECTED_SET samples={len(records)} unchanged_from_r1={unchanged}')
    print('FROZEN samples=28 (16 byte-identical to r1, 12 new)')


def rehearse(args):
    """Fixture sessions through review, freeze and kit; proves plumbing only, never perception."""
    if 'rehearsal' not in args.run.name or (args.run / 'formal').exists():
        raise SystemExit('REHEARSAL_NEEDS_A_NEW_RUN_NAMED_*rehearsal*')
    accepted = []
    for k, scene in enumerate(SCENES):
        session = f'own-{scene}-fixture'
        folder = args.run / 'formal' / session
        folder.mkdir(parents=True)
        frames = []
        for shot in range(1, FRAMES_PER_SCENE + 1):
            image = np.full((360, 640, 3), 40 + 20 * k, np.uint8)
            cv2.rectangle(image, (40 * shot, 100), (40 * shot + 80, 220), (0, 60 * shot, 200), -1)
            png = folder / f'{shot}.png'
            cv2.imwrite(str(png), image)
            frames.append({'shot': shot, 'png': png.name, 'png_sha256': sha(png), 'mean_luma': float(image.mean())})
        save(folder / 'session.json', {'session_id': session, 'scene': scene, 'source': 'synthetic_fixture',
                                       'frames': frames})
        accepted.append(session)
    save(args.run / 'review.json', {'accepted': accepted, 'rejected': {}})
    freeze(args)
    kit(args)


def trt(args):
    records = json.loads((args.run / 'set/input-manifest.json').read_text())['records']
    if any(r['source'] == 'synthetic_fixture' for r in records):
        raise SystemExit('REHEARSAL_SET_HAS_FIXTURES: not usable as scene results')
    out = args.run / 'trt'
    out.mkdir()
    model = out / 'model'
    model.mkdir()
    for path in (args.base / 'inputs/model').iterdir():
        shutil.copy2(path, model / path.name)
    lib = {'LD_LIBRARY_PATH': str(args.base / 'offline/lib')}
    run([args.base / 'offline/bin/edgevision_yolo_tensor_probe', model / 'yolov8n.onnx', args.run / 'set/corpus',
         out / 'fp16'], log=out / 'probe.log', env=lib)
    package = out / 'ort-package'
    make_package(args, package, groups=('j01',))
    run([sys.executable, '-B', tool('j01_host_reference.py'), '--root', package, '--group', 'j01', '--out',
         out / 'ort-cpu', '--skip-cuda'], log=out / 'ort.log')
    run([sys.executable, '-B', tool('j01_compare.py'), '--package', args.run / 'set',
         '--backend', f"ort-cpu-jetson={out / 'ort-cpu/j01/cpu'}", '--backend', f"trt-fp16={out / 'fp16'}",
         '--out', out / 'comparison'], log=out / 'compare.log')
    print((out / 'compare.log').read_text()[-1500:])


def make_package(args, target, groups=('j01', 'm3fixed')):
    target.mkdir()
    (target / 'tools').mkdir()
    (target / 'model').mkdir()
    for name in ('j01_host_reference.py', 'yolo_reference.py', 'j01_compare.py', 'j01_dataset.py'):
        shutil.copy2(tool(name), target / 'tools' / name)
    shutil.copy2(tool('j01_run_host.sh'), target / 'run_host.sh')
    shutil.copy2(PROJECT / 'docs/j01-host-retest.md', target / 'HOST_RETEST.md')
    shutil.copy2(tool('requirements-j01-host.txt'), target / 'requirements-host.txt')
    shutil.copy2(args.base / 'inputs/model/yolov8n.onnx', target / 'model/yolov8n.onnx')
    shutil.copy2(PROJECT / 'models/yolov8n-coco.json', target / 'yolov8n-coco.json')
    for group in groups:
        shutil.copytree(args.run / 'set' if group == 'j01' else args.base / 'inputs/m3fixed', target / group)
    files = sorted(p for p in target.rglob('*') if p.is_file())
    (target / 'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(target).as_posix()}\n' for p in files))


def kit(args):
    if not (args.run / 'set/input-manifest.json').is_file():
        raise SystemExit('FREEZE_FIRST')
    folder = args.run / 'kit'
    make_package(args, folder)
    archive = args.run / f'j01-host-kit-{args.run.name}.zip'
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(folder.rglob('*')):
            if p.is_file():
                z.write(p, p.relative_to(folder).as_posix())
    digest = sha(archive)
    (args.run / f'{archive.name}.sha256').write_text(f'{digest}  {archive.name}\n')
    print(f"""KIT {archive}
sha256 {digest}
On the 5070 (WSL):
  unzip {archive.name} -d ~/j01-kit-{args.run.name} && cd ~/j01-kit-{args.run.name}
  Follow HOST_RETEST.md step by step; it must end with J01_HOST_PASS and exit=0.
  run_host.sh exits 0 even when tests or inference fail: its exit code or pc-out.zip alone is not a pass.
Then copy pc-out.zip to {args.run}/pc-out.zip and run:
  python3 -B {tool('j01_evening.py')} --run {args.run} compare-pc {args.run}/pc-out.zip""")


def compare_pc(args):
    out = args.run / 'pc'
    out.mkdir()
    with zipfile.ZipFile(args.zip) as z:
        z.extractall(out)
    subprocess.run(['sha256sum', '-c', 'SHA256SUMS', '--quiet'], cwd=out / 'reference', check=True)
    summary = json.loads((out / 'reference/summary.json').read_text())
    status = {g: (v['cpu'], v['cuda']) for g, v in summary['groups'].items()}
    print('5070 status', status)
    if 'j01' not in status or any(s != ('PASS', 'PASS') for s in status.values()):
        raise SystemExit(f'HOST_CPU_OR_CUDA_NOT_PASS {status}')
    reference = out / 'reference/j01'
    backends = ['--backend', f'ort-cpu-pc={reference / "cpu"}']
    if (reference / 'cuda').is_dir():
        backends += ['--backend', f'ort-cuda-pc={reference / "cuda"}']
    backends += ['--backend', f"trt-fp16={args.run / 'trt/fp16'}"]
    run([sys.executable, '-B', tool('j01_compare.py'), '--package', args.run / 'set', *backends,
         '--out', out / 'comparison'], log=out / 'compare.log')
    print((out / 'compare.log').read_text()[-2000:])


def usb(args):
    number = 1 + len(list(args.run.glob('usb-r*')))
    out = args.run / f'usb-r{number}'
    run(['bash', tool('j01_usb_run.sh'), INFERENCE_PROBE, DEVICE, args.base / 'inputs/model/yolov8n.onnx',
         PROJECT / 'models/coco80-labels.txt', out, args.seconds])
    run([sys.executable, '-B', tool('j01_stats.py'), '--run', out / 'probe', '--seconds', args.seconds,
         '--tegrastats', out / 'tegrastats.log', '--out', out / 'stats.json'])
    rows = [json.loads(line) for line in (out / 'probe/detections.jsonl').read_text().splitlines()]
    labels = {}
    for r in rows:
        for d in r['detections']:
            labels[d['label']] = labels.get(d['label'], 0) + 1
    hit = sum(bool(r['detections']) for r in rows)
    save(out / 'targets.json', {'results': len(rows), 'results_with_detections': hit, 'label_counts': labels})
    print(f'results={len(rows)} with_detections={hit} labels={labels}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=pathlib.Path, required=True)
    parser.add_argument('--base', type=pathlib.Path, default=BASE)
    sub = parser.add_subparsers(dest='step', required=True)
    sub.add_parser('preflight')
    sub.add_parser('rehearse')
    p = sub.add_parser('capture')
    p.add_argument('scene', choices=SCENES)
    p.add_argument('--delay', type=float, default=3)
    p.add_argument('--interval', type=float, default=6)
    p = sub.add_parser('accept')
    p.add_argument('session')
    p = sub.add_parser('reject')
    p.add_argument('session')
    p.add_argument('--reason')
    sub.add_parser('freeze')
    sub.add_parser('trt')
    sub.add_parser('kit')
    p = sub.add_parser('compare-pc')
    p.add_argument('zip', type=pathlib.Path)
    p = sub.add_parser('usb')
    p.add_argument('seconds', nargs='?', type=int, default=90)
    args = parser.parse_args()
    args.run = args.run.resolve()
    args.run.mkdir(parents=True, exist_ok=True)
    steps = {'preflight': preflight, 'rehearse': rehearse, 'capture': capture, 'accept': lambda a: review(a, True),
             'reject': lambda a: review(a, False), 'freeze': freeze, 'trt': trt, 'kit': kit,
             'compare-pc': compare_pc, 'usb': usb}
    steps[args.step](args)


if __name__ == '__main__':
    main()
