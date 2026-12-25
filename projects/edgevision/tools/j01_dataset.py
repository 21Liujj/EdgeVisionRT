#!/usr/bin/env python3
"""J01 frozen desktop set: camera capture, licensed COCO picks and input tensors.

capture: single-owner V4L2 stills (YUYV kept, lossless PNG for inference).
build:   manifest, truth (separate from predictions) and the tensor corpus read by
         edgevision_yolo_tensor_probe / preprocess probes.
"""
import argparse
import csv
import hashlib
import json
import pathlib
import subprocess
import time
import zipfile

import cv2
import numpy as np

from yolo_reference import letterbox, save, sha, sha_bytes

SCENES = ('empty', 'single', 'pair', 'occlusion')
ALLOWED_COCO_LICENSES = {4, 5, 7, 8}  # CC BY, CC BY-SA, no known restrictions, US government
SYNTHETIC = [(1000001, (360, 640), (0, 0, 0)), (1000002, (337, 181), (114, 114, 114)),
             (1000003, (181, 337), (255, 0, 0)), (1000004, (641, 479), (0, 0, 255))]


def v4l2(device, *args):
    return subprocess.run(['v4l2-ctl', '-d', device, *args], check=True, capture_output=True,
                          text=True, timeout=30).stdout


def capture(args):
    if args.scene not in SCENES:
        raise ValueError('UNKNOWN_SCENE')
    busy = subprocess.run(['fuser', args.device], capture_output=True, text=True)
    if busy.stdout.strip():
        raise RuntimeError('CAMERA_BUSY: ' + busy.stdout)
    args.out.mkdir(parents=True, exist_ok=True)
    session = f"own-{args.scene}-{time.strftime('%Y%m%d-%H%M%S')}"
    folder = args.out / session
    folder.mkdir()
    frames = []
    time.sleep(args.delay)
    for shot in range(1, args.count + 1):
        if shot > 1:
            time.sleep(args.interval)
        raw = folder / f'{shot}.yuyv'
        # Skip 45 frames so auto exposure / white balance settle after each open.
        v4l2(args.device, f'--set-fmt-video=width={args.width},height={args.height},pixelformat=YUYV',
             f'--set-parm={args.fps}', '--stream-mmap=4', '--stream-skip=45', '--stream-count=1',
             f'--stream-to={raw}')
        data = np.fromfile(raw, np.uint8)
        if data.size != args.width * args.height * 2:
            raise RuntimeError('FRAME_SIZE_MISMATCH')
        bgr = cv2.cvtColor(data.reshape(args.height, args.width, 2), cv2.COLOR_YUV2BGR_YUY2)
        png = folder / f'{shot}.png'
        if not cv2.imwrite(str(png), bgr):
            raise RuntimeError('PNG_WRITE_FAILED')
        mean = float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean())
        frames.append({'shot': shot, 'wall_time': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                       'yuyv': raw.name, 'yuyv_sha256': sha(raw), 'png': png.name,
                       'png_sha256': sha(png), 'mean_luma': round(mean, 2)})
        print(f'captured {session} shot {shot} mean_luma={mean:.1f}', flush=True)
    save(folder / 'session.json', {
        'session_id': session, 'scene': args.scene, 'source': 'own_usb_capture',
        'authorization': 'project owner, local J01 use only', 'device': args.device,
        'format': v4l2(args.device, '--get-fmt-video', '--get-parm'),
        'controls': v4l2(args.device, '--get-ctrl=brightness,contrast,saturation,gain,auto_exposure,'
                         'white_balance_automatic,power_line_frequency,sharpness'),
        'conversion': f'OpenCV {cv2.__version__} COLOR_YUV2BGR_YUY2', 'frames': frames})


def coco_index(annotation_zip):
    with zipfile.ZipFile(annotation_zip) as z:
        data = json.loads(z.read('annotations/instances_val2017.json'))
    categories = {c['id']: c['name'] for c in data['categories']}
    images = {i['id']: i for i in data['images']}
    by_image = {}
    for a in data['annotations']:
        by_image.setdefault(a['image_id'], []).append(a)
    licenses = {l['id']: l for l in data['licenses']}
    return categories, images, by_image, licenses


def coco_scene_matches(scene, annotations, categories):
    names = [categories[a['category_id']] for a in annotations if not a['iscrowd']]
    crowd = {categories[a['category_id']] for a in annotations if a['iscrowd']}
    if crowd & {'cup', 'bottle'}:
        return False
    cups, bottles = names.count('cup'), names.count('bottle')
    if scene == 'empty':
        return cups + bottles == 0 and 'dining table' in names and 'person' not in names
    if scene == 'single':
        return cups + bottles == 1 and 'dining table' in names
    if scene == 'pair':
        return (cups, bottles) in ((2, 0), (0, 2))
    if scene == 'occlusion':
        def overlap(a, b):
            ax, ay, aw, ah = a['bbox']; bx, by, bw, bh = b['bbox']
            return min(ax + aw, bx + bw) > max(ax, bx) and min(ay + ah, by + bh) > max(ay, by)
        people = [a for a in annotations if categories[a['category_id']] == 'person']
        items = [a for a in annotations if categories[a['category_id']] in ('cup', 'bottle')]
        return any(overlap(p, i) for p in people for i in items)
    raise ValueError('UNKNOWN_SCENE')


def add_sample(out, records, rows, sample_id, rgb, meta):
    chw, g = letterbox(rgb)
    corpus = out / 'corpus'
    (corpus / f'{sample_id}.u8').write_bytes(chw.tobytes())
    (corpus / f'{sample_id}.rgb').write_bytes(rgb.tobytes())
    rows.append(f"{sample_id}\t{g['width']}\t{g['height']}\t{g['left']}\t{g['top']}\t{g['scale']:.12g}\t1\n")
    normalized = chw.astype(np.float32) / np.float32(255)
    records.append({'image_id': sample_id, **g, 'fixed': True, **meta,
                    'rgb_sha256': sha_bytes(rgb.tobytes()), 'u8_sha256': sha_bytes(chw.tobytes()),
                    'f32_sha256': sha_bytes(normalized.tobytes())})


def decode_rgb(data):
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('IMAGE_DECODE_FAILED')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def build(args):
    labels = args.labels.read_text().split('\n')
    labels = [l for l in labels if l]
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'corpus').mkdir()
    (args.out / 'images').mkdir()
    records, rows, truth = [], [], {}
    notes = json.loads(args.own_truth.read_text()) if args.own_truth else {}
    sample_id = 2000000
    seen_hashes = set()

    accepted = None
    if args.sessions:
        accepted = json.loads(args.sessions.read_text())['accepted']
        if len(accepted) != len(set(accepted)):
            raise ValueError('DUPLICATE_ACCEPTED_SESSION')
    session_files = sorted(args.captures.glob('*/session.json')) if args.captures else []
    if accepted is not None:
        available = {f.parent.name: f for f in session_files}
        missing = sorted(set(accepted) - set(available))
        if missing:
            raise ValueError(f'ACCEPTED_SESSION_MISSING {missing}')
        session_files = [available[name] for name in sorted(accepted)]
    for session_file in session_files:
        session = json.loads(session_file.read_text())
        source = session.get('source', 'own_usb_capture')
        if source not in ('own_usb_capture', 'synthetic_fixture'):
            raise ValueError(f'UNKNOWN_SESSION_SOURCE {source}')
        note = notes.get(session['session_id'])
        for frame in session['frames']:
            sample_id += 1
            data = (session_file.parent / frame['png']).read_bytes()
            if sha_bytes(data) != frame['png_sha256']:
                raise ValueError('CAPTURE_HASH_MISMATCH')
            if frame['png_sha256'] in seen_hashes:
                raise ValueError('DUPLICATE_SAMPLE')
            seen_hashes.add(frame['png_sha256'])
            relative = f'images/{sample_id}.png'
            (args.out / relative).write_bytes(data)
            add_sample(args.out, records, rows, sample_id, decode_rgb(data), {
                'session_id': session['session_id'], 'source': source, 'scene': session['scene'],
                'path': relative, 'file_sha256': frame['png_sha256'], 'split': 'j01_diagnostic',
                'annotation_status': 'owner_scene_counts' if note else 'unlabeled'})
            truth[sample_id] = {'status': 'owner_scene_counts' if note else 'unlabeled',
                                'scene': session['scene'], 'boxes': None,
                                'counts': note.get('counts') if note else None,
                                'note': note.get('note') if note else None}

    if args.coco_selection:
        selection = json.loads(args.coco_selection.read_text())
        categories, images, by_image, licenses = coco_index(args.coco_annotations)
        ordered = sorted(categories)
        if [categories[c] for c in ordered] != labels:
            raise ValueError('LABEL_ORDER_MISMATCH')
        with zipfile.ZipFile(args.coco_images) as z:
            for scene in SCENES:
                for image_id in selection.get(scene, []):
                    info = images[image_id]
                    if info['license'] not in ALLOWED_COCO_LICENSES:
                        raise ValueError(f'LICENSE_NOT_ALLOWED {image_id}')
                    annotations = by_image.get(image_id, [])
                    if not coco_scene_matches(scene, annotations, categories):
                        raise ValueError(f'SCENE_RULE_MISMATCH {scene} {image_id}')
                    data = z.read('val2017/' + info['file_name'])
                    digest = sha_bytes(data)
                    if digest in seen_hashes:
                        raise ValueError('DUPLICATE_SAMPLE')
                    seen_hashes.add(digest)
                    rgb = decode_rgb(data)
                    if rgb.shape[:2] != (info['height'], info['width']):
                        raise ValueError('IMAGE_GEOMETRY_MISMATCH')
                    relative = f"images/{image_id}.jpg"
                    (args.out / relative).write_bytes(data)
                    add_sample(args.out, records, rows, image_id, rgb, {
                        'session_id': f'coco-val2017-{image_id}', 'source': 'coco_val2017', 'scene': scene,
                        'path': relative, 'file_sha256': digest, 'split': 'j01_diagnostic',
                        'annotation_status': 'coco_human',
                        'license': licenses[info['license']]['name'], 'license_url': licenses[info['license']]['url'],
                        'origin_url': info.get('flickr_url'), 'coco_url': info.get('coco_url')})
                    boxes = []
                    for a in annotations:
                        x, y, w, h = a['bbox']
                        boxes.append({'class_id': ordered.index(a['category_id']), 'name': categories[a['category_id']],
                                      'bbox': [x, y, x + w, y + h], 'crowd': bool(a['iscrowd'])})
                    truth[image_id] = {'status': 'coco_human', 'scene': scene, 'boxes': boxes,
                                       'counts': None, 'note': None}

    for image_id, shape, color in SYNTHETIC:
        rgb = np.empty((*shape, 3), np.uint8)
        rgb[:] = color
        add_sample(args.out, records, rows, image_id, rgb, {
            'session_id': 'synthetic', 'source': 'synthetic_uniform', 'scene': 'synthetic', 'path': None,
            'file_sha256': None, 'split': 'j01_fixture', 'annotation_status': 'fixture'})
        truth[image_id] = {'status': 'fixture', 'scene': 'synthetic', 'boxes': [], 'counts': None, 'note': None}

    ids = [r['image_id'] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError('DUPLICATE_SAMPLE_ID')
    (args.out / 'corpus' / 'inputs.tsv').write_text(''.join(rows), encoding='utf-8', newline='\n')
    save(args.out / 'input-manifest.json', {'opencv_version': cv2.__version__, 'numpy_version': np.__version__,
                                             'records': records})
    save(args.out / 'truth.json', truth)
    with (args.out / 'coverage.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['scene', 'own', 'coco', 'synthetic'])
        for scene in (*SCENES, 'synthetic'):
            writer.writerow([scene] + [sum(r['scene'] == scene and r['source'] == s for r in records)
                                       for s in ('own_usb_capture', 'coco_val2017', 'synthetic_uniform')])
    print((args.out / 'coverage.csv').read_text(), end='')


def m3_regression(args):
    """The 24 frozen M3 fixed inputs with COCO truth, packaged as a separate group (not J01 scenes)."""
    labels = [l for l in args.labels.read_text().split('\n') if l]
    records_in = [r for r in json.loads(args.m3_manifest.read_text())['records'] if r['fixed']]
    with zipfile.ZipFile(args.m3_package) as z:
        annotations = json.loads(z.read('instances_subset.json'))
    categories = sorted(c['id'] for c in annotations['categories'])
    names = {c['id']: c['name'] for c in annotations['categories']}
    if [names[c] for c in categories] != labels:
        raise ValueError('LABEL_ORDER_MISMATCH')
    licenses = {l['id']: l['name'] for l in annotations['licenses']}
    images = {i['id']: i for i in annotations['images']}
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'corpus').mkdir()
    records, rows, truth = [], [], {}
    for old in records_in:
        iid = old['image_id']
        data = (args.m3_corpus / f'{iid}.rgb').read_bytes()
        if sha_bytes(data) != old['rgb_sha256']:
            raise ValueError(f'M3_RGB_CHANGED {iid}')
        rgb = np.frombuffer(data, np.uint8).reshape(old['height'], old['width'], 3)
        synthetic = old['kind'] == 'synthetic_uniform'
        add_sample(args.out, records, rows, iid, rgb, {
            'session_id': 'm3-fixed', 'source': old['kind'], 'scene': 'synthetic' if synthetic else 'm3_regression',
            'path': None, 'file_sha256': None, 'split': 'm3_regression',
            'annotation_status': 'fixture' if synthetic else 'coco_human',
            'license': None if synthetic else licenses.get(images[iid].get('license'))})
        if records[-1]['u8_sha256'] != old['u8_sha256']:
            raise ValueError(f'LETTERBOX_DRIFT {iid}')
        boxes = []
        for a in annotations['annotations']:
            if a['image_id'] == iid:
                x, y, w, h = a['bbox']
                boxes.append({'class_id': categories.index(a['category_id']), 'name': names[a['category_id']],
                              'bbox': [x, y, x + w, y + h], 'crowd': bool(a['iscrowd'])})
        truth[iid] = {'status': 'fixture' if synthetic else 'coco_human',
                      'scene': records[-1]['scene'], 'boxes': boxes, 'counts': None, 'note': None}
    (args.out / 'corpus' / 'inputs.tsv').write_text(''.join(rows), encoding='utf-8', newline='\n')
    save(args.out / 'input-manifest.json', {'opencv_version': cv2.__version__, 'numpy_version': np.__version__,
                                             'records': records})
    save(args.out / 'truth.json', truth)
    print(f"m3 regression samples={len(records)} byte-identical preprocessing verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    p = sub.add_parser('capture')
    p.add_argument('--device', required=True)
    p.add_argument('--scene', required=True, choices=SCENES)
    p.add_argument('--out', type=pathlib.Path, required=True)
    p.add_argument('--count', type=int, default=3)
    p.add_argument('--delay', type=float, default=3)
    p.add_argument('--interval', type=float, default=8)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=360)
    p.add_argument('--fps', type=int, default=30)
    p = sub.add_parser('build')
    p.add_argument('--labels', type=pathlib.Path, required=True)
    p.add_argument('--captures', type=pathlib.Path)
    p.add_argument('--own-truth', type=pathlib.Path)
    p.add_argument('--sessions', type=pathlib.Path, help='JSON {"accepted": [session_id, ...]}; others are ignored')
    p.add_argument('--coco-selection', type=pathlib.Path)
    p.add_argument('--coco-images', type=pathlib.Path)
    p.add_argument('--coco-annotations', type=pathlib.Path)
    p.add_argument('--out', type=pathlib.Path, required=True)
    p = sub.add_parser('m3')
    p.add_argument('--labels', type=pathlib.Path, required=True)
    p.add_argument('--m3-manifest', type=pathlib.Path, required=True)
    p.add_argument('--m3-corpus', type=pathlib.Path, required=True)
    p.add_argument('--m3-package', type=pathlib.Path, required=True)
    p.add_argument('--out', type=pathlib.Path, required=True)
    args = parser.parse_args()
    {'capture': capture, 'build': build, 'm3': m3_regression}[args.mode](args)


if __name__ == '__main__':
    main()
