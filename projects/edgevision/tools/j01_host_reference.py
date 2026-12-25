#!/usr/bin/env python3
"""J01 reference on the frozen package: ORT CPU FP32 and, if present, ORT CUDA.

CUDA counts as executed only when the ORT profile shows kernels running on the
CUDAExecutionProvider; an installed provider or a visible GPU is not enough.
Also usable on Jetson (CPU only) as an auxiliary reference.
"""
import argparse
import collections
import hashlib
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import traceback
import zipfile

import cv2
import numpy as np

from yolo_reference import decode, letterbox, save, sha, sha_bytes


def verify_sums(root):
    listing = root / 'SHA256SUMS'
    count = 0
    for line in listing.read_text().splitlines():
        digest, name = line.split(None, 1)
        if sha(root / name.lstrip('*')) != digest:
            raise ValueError('PACKAGE_HASH_MISMATCH ' + name)
        count += 1
    return count


def nvidia_smi(*query):
    if not shutil.which('nvidia-smi'):
        return 'nvidia-smi not found'
    try:
        return subprocess.run(['nvidia-smi', *query], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError) as error:
        return repr(error)


def input_tensor(package, record):
    data = (package / 'corpus' / f"{record['image_id']}.u8").read_bytes()
    if sha_bytes(data) != record['u8_sha256']:
        raise ValueError('CORPUS_CHANGED')
    x = np.frombuffer(data, np.uint8).astype(np.float32).reshape(1, 3, 640, 640) / np.float32(255)
    if sha_bytes(x.tobytes()) != record['f32_sha256']:
        raise ValueError('NORMALIZATION_CHANGED')
    return x


def input_audit(package, records):
    """First deviation candidates before inference: file decode and preprocessing on this machine."""
    audit = []
    for r in records:
        rgb = np.fromfile(package / 'corpus' / f"{r['image_id']}.rgb", np.uint8).reshape(r['height'], r['width'], 3)
        item = {'image_id': r['image_id'], 'rgb_sha256_ok': sha_bytes(rgb.tobytes()) == r['rgb_sha256']}
        if r['path']:
            bgr = cv2.imread(str(package / r['path']), cv2.IMREAD_COLOR)
            item['local_decode_matches'] = bgr is not None and \
                sha_bytes(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tobytes()) == r['rgb_sha256']
        chw, _ = letterbox(rgb)
        frozen = np.fromfile(package / 'corpus' / f"{r['image_id']}.u8", np.uint8).reshape(chw.shape)
        delta = np.abs(chw.astype(np.int16) - frozen.astype(np.int16))
        item.update(local_letterbox_max_abs_u8=int(delta.max()), local_letterbox_unequal=int((delta != 0).sum()))
        audit.append(item)
    return audit


def run(session, package, records, folder):
    folder.mkdir()
    with (folder / 'detections.jsonl').open('w') as stream:
        for r in records:
            y = session.run(['output0'], {'images': input_tensor(package, r)})[0]
            (folder / f"{r['image_id']}.f32").write_bytes(y.astype(np.float32).tobytes())
            stream.write(json.dumps({'image_id': r['image_id'], 'display': decode(y, r),
                                     'evaluation': decode(y, r, .001, True)}, allow_nan=False) + '\n')


def provider_kernels(profile_path):
    counts = collections.Counter()
    for event in json.loads(pathlib.Path(profile_path).read_text()):
        if event.get('cat') == 'Node' and event.get('name', '').endswith('_kernel_time'):
            counts[event.get('args', {}).get('provider', 'unknown')] += 1
    return dict(counts)


def run_group(ort, model, package, records, out, skip_cuda):
    """CPU reference then CUDA on one frozen group; returns the group status."""
    out.mkdir()
    status = {'samples': len(records), 'cpu': 'FAIL', 'cuda': 'NOT_ATTEMPTED'}
    save(out / 'input-audit.json', input_audit(package, records))

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), sess_options=options, providers=['CPUExecutionProvider'])
    run(session, package, records, out / 'cpu')
    status['cpu'] = 'PASS'
    print(f'{out.name}: CPU reference PASS', flush=True)

    if skip_cuda:
        status['cuda'] = 'SKIPPED'
    elif 'CUDAExecutionProvider' not in ort.get_available_providers():
        status['cuda'] = 'BLOCKED: CUDAExecutionProvider not available'
    else:
        try:
            if hasattr(ort, 'preload_dlls'):
                ort.preload_dlls()
            options = ort.SessionOptions()
            options.enable_profiling = True
            options.profile_file_prefix = str(out / 'ort-cuda-profile')
            session = ort.InferenceSession(str(model), sess_options=options,
                                           providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
            status['cuda_session_providers'] = session.get_providers()
            if session.get_providers()[0] != 'CUDAExecutionProvider':
                raise RuntimeError('CUDA provider fell back to ' + str(session.get_providers()))
            run(session, package, records, out / 'cuda')
            status['nvidia_smi_during_run'] = nvidia_smi(
                '--query-compute-apps=pid,process_name,used_memory', '--format=csv')
            status['this_pid'] = os.getpid()
            profile = session.end_profiling()
            status['cuda_profile'] = pathlib.Path(profile).name
            status['kernel_events_by_provider'] = provider_kernels(profile)
            if not status['kernel_events_by_provider'].get('CUDAExecutionProvider'):
                raise RuntimeError('No kernel executed on CUDAExecutionProvider')
            status['cuda'] = 'PASS'
        except Exception as error:  # keep the CPU reference and record why CUDA failed
            status['cuda'] = 'FAIL: ' + repr(error)
            (out / 'cuda-error.log').write_text(traceback.format_exc())
    print(f'{out.name}: CUDA reference', status['cuda'], flush=True)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=pathlib.Path, required=True, help='package with SHA256SUMS, model/, contract')
    parser.add_argument('--group', action='append', required=True, help='input group folder under --root (repeatable)')
    parser.add_argument('--out', type=pathlib.Path, required=True)
    parser.add_argument('--skip-cuda', action='store_true')
    args = parser.parse_args()
    import onnxruntime as ort

    root = args.root.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'summary.json').exists():
        raise SystemExit('OUTPUT_ALREADY_HAS_RESULTS: use a new --out directory')
    summary = {'package_files_verified': verify_sums(root), 'python': sys.version,
               'platform': platform.platform(), 'onnxruntime': ort.__version__, 'numpy': np.__version__,
               'opencv': cv2.__version__, 'available_providers': ort.get_available_providers(),
               'nvidia_smi': nvidia_smi('--query-gpu=name,driver_version,memory.total,memory.used',
                                        '--format=csv'), 'groups': {}}
    contract = json.loads((root / 'yolov8n-coco.json').read_text(encoding='utf-8'))
    model = root / 'model' / 'yolov8n.onnx'
    summary['onnx_sha256'] = sha(model)
    if summary['onnx_sha256'] != contract['onnx_sha256']:
        raise ValueError('ONNX_HASH_MISMATCH')
    for group in args.group:
        package = root / group
        records = json.loads((package / 'input-manifest.json').read_text())['records']
        summary['groups'][group] = run_group(ort, model, package, records, args.out / group, args.skip_cuda)

    save(args.out / 'summary.json', summary)
    files = sorted(p for p in args.out.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
    (args.out / 'SHA256SUMS').write_text(''.join(
        f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(args.out).as_posix()}\n' for p in files))
    archive = args.out.parent / (args.out.name + '.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in files + [args.out / 'SHA256SUMS']:
            z.write(p, p.relative_to(args.out).as_posix())
    print(f'RESULT_ARCHIVE {archive.resolve()} sha256={sha(archive)}')


if __name__ == '__main__':
    main()
