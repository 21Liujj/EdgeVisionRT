#!/usr/bin/env python3
"""J04 post-processing optimisation study on Jetson (same engine, same images, same thresholds).

  bench    --variant V --out DIR   segmented latency, one variant per process (isolated peaks)
  accuracy --variant V --out DIR   box/mask AP, agreement with e0 detections, anchor error
  report   --out DIR               tables from the saved runs

Variants change one switch from e0, except cpu-all/gpu/gpu-pre which combine them.
Latency excludes JPEG decoding; 'post' is everything after the engine has completed on the GPU
(device-to-host copy + decode), 'decode' is the previous definition (decode only).
"""
import argparse
import json
import math
import pathlib
import re
import resource
import subprocess
import sys
import time
import zipfile

import cv2
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'perception'))
from edgevision_perception import rtmdet_ins as ins
from edgevision_perception.rtmdet_post import GpuPost, PostConfig, Timer, decode_cpu
from edgevision_perception.trt_runner import Engine
from yolo_reference import save, sha

COCO = pathlib.Path.home() / 'jetson-deploy-lab/data/coco/downloads'
VARIANTS = {
    'e0': {},
    'nms-area': {'nms': 'area_once'},
    'nms-tv': {'nms': 'torchvision'},
    'grid': {'grid': 'cached'},
    'conv': {'conv': 'grouped'},
    'interp': {'interp': 'batched'},
    'cpu-all': {'nms': 'torchvision', 'grid': 'cached', 'conv': 'grouped', 'interp': 'batched'},
    'gpu': {'device': 'gpu'},
    'gpu-pre': {'device': 'gpu', 'pre': 'gpu'},
}


def percentile(values, p):
    ordered = sorted(values)
    return ordered[max(1, math.ceil(p * len(ordered))) - 1] if ordered else 'NA'


class Pipeline:
    def __init__(self, engine_path, variant):
        spec = dict(VARIANTS[variant])
        self.device = spec.pop('device', 'cpu')
        self.pre = spec.pop('pre', 'cpu')
        self.config = PostConfig(**spec)
        self.engine = Engine(engine_path)
        self.gpu_post = GpuPost(self.engine.stream) if self.device == 'gpu' else None
        if self.pre == 'gpu':
            self.mean = torch.tensor(ins.MEAN, device='cuda')[:, None, None]
            self.std = torch.tensor(ins.STD, device='cuda')[:, None, None]

    def __call__(self, bgr, mask_score=0.3):
        t = Timer()
        start = time.perf_counter()
        with t('preprocess'):
            if self.pre == 'gpu':
                canvas, meta = ins.letterbox_canvas(bgr)
            else:
                x, meta = ins.preprocess(bgr)
        with t('h2d'):
            if self.pre == 'gpu':
                tensor = torch.from_numpy(canvas).cuda().permute(2, 0, 1).float()
                feeds = {'input': ((tensor - self.mean) / self.std)[None].contiguous()}
            else:
                feeds = self.engine.upload({'input': x})
            torch.cuda.synchronize()
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with t('trt_submit'):
            begin.record(self.engine.stream)
            outputs = self.engine.enqueue(feeds)
            end.record(self.engine.stream)
        with t('trt_wait'):
            self.engine.stream.synchronize()
        t.ms['trt_gpu'] = begin.elapsed_time(end)
        after_engine = time.perf_counter()
        if self.device == 'gpu':
            dets = self.gpu_post(outputs, meta, t, mask_score)
            for name, value in self.gpu_post.gpu_ms().items():
                t.ms['gpu_' + name] = value
        else:
            with t('d2h'):
                host = self.engine.download()
            decode_start = time.perf_counter()
            dets = decode_cpu(host, meta, self.config, t, mask_score)
            t.ms['decode'] = (time.perf_counter() - decode_start) * 1000
        done = time.perf_counter()
        t.ms['post'] = (done - after_engine) * 1000
        t.ms['total'] = (done - start) * 1000
        return dets, t.ms


def load_images(manifest):
    ids = [r['image_id'] for r in json.loads(manifest.read_text())['records']]
    with zipfile.ZipFile(COCO / 'val2017.zip') as z:
        return ids, [cv2.imdecode(np.frombuffer(z.read(f'val2017/{i:012d}.jpg'), np.uint8), 1) for i in ids]


def parse_tegrastats(path):
    keys = {'ram_mb': r'RAM (\d+)/', 'swap_mb': r'SWAP (\d+)/', 'gr3d_pct': r'GR3D_FREQ (\d+)%',
            'tj_c': r'tj@([\d.]+)C', 'vdd_in_mw': r'VDD_IN (\d+)mW'}
    values = {k: [] for k in [*keys, 'cpu_pct']}
    for line in path.read_text().splitlines():
        for key, pattern in keys.items():
            found = re.search(pattern, line)
            if found:
                values[key].append(float(found.group(1)))
        cpus = re.search(r'CPU \[([^\]]+)\]', line)
        if cpus:
            loads = [float(c.split('%')[0]) for c in cpus.group(1).split(',') if '%' in c]
            values['cpu_pct'].append(sum(loads) / len(loads))
    return {k: {'mean': round(sum(v) / len(v), 1), 'max': max(v)} if v else 'NA' for k, v in values.items()}


def bench(args):
    out = args.out / f"bench-{args.variant}{'-maskall' if args.mask_score < 0.3 else ''}"
    out.mkdir(parents=True, exist_ok=False)
    ids, images = load_images(args.manifest)
    pipeline = Pipeline(args.engine, args.variant)
    for bgr in images[:args.warmup]:
        pipeline(bgr, args.mask_score)
    torch.cuda.reset_peak_memory_stats()
    tegra = subprocess.Popen(['tegrastats', '--interval', '500'], stdout=(out / 'tegrastats.log').open('w'))
    samples = []
    try:
        for repeat in range(args.passes):
            for image_id, bgr in zip(ids, images):
                dets, ms = pipeline(bgr, args.mask_score)
                samples.append({'image_id': image_id, 'pass': repeat, 'detections': len(dets),
                                'masks': sum('mask' in d for d in dets), 'ms': ms})
    finally:
        tegra.terminate()
        tegra.wait(timeout=10)
    (out / 'samples.jsonl').write_text(''.join(json.dumps(s) + '\n' for s in samples))
    stages = sorted({k for s in samples for k in s['ms']})
    summary = {'variant': args.variant, 'switches': VARIANTS[args.variant], 'images': len(ids),
               'passes': args.passes, 'warmup_images': args.warmup, 'samples': len(samples),
               'engine_sha256': sha(args.engine), 'torch_threads': torch.get_num_threads(),
               'power_mode': subprocess.run(['nvpmodel', '-q'], capture_output=True, text=True).stdout.split('\n')[0],
               'masks_per_image': {'p50': percentile([s['masks'] for s in samples], .5),
                                   'max': max(s['masks'] for s in samples)},
               'stages_ms': {k: {f'p{int(p * 100)}': round(percentile([s['ms'].get(k, 0.0) for s in samples], p), 3)
                                 for p in (.5, .95, .99)} for k in stages},
               'torch_peak_gpu_mb': round(torch.cuda.max_memory_allocated() / 2**20, 1),
               'process_peak_rss_mb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
               'tegrastats': parse_tegrastats(out / 'tegrastats.log')}
    save(out / 'summary.json', summary)
    s = summary['stages_ms']
    print(f"{args.variant}: post p50={s['post']['p50']} p95={s['post']['p95']} total p50={s['total']['p50']} "
          f"p95={s['total']['p95']} rss={summary['process_peak_rss_mb']}")


def accuracy(args):
    from pycocotools import mask as mask_util
    from pycocotools.coco import COCO as CocoApi
    from pycocotools.cocoeval import COCOeval
    from edgevision_perception.tracking import box_iou, contact_anchor, mask_iou
    name = args.variant + ('-maskall' if args.mask_score < 0.3 else '')
    out = args.out / f'accuracy-{name}'
    out.mkdir(parents=True, exist_ok=False)
    ids, images = load_images(args.manifest)
    truth_path = args.out / 'truth.json'
    if not truth_path.exists():
        with zipfile.ZipFile(COCO / 'annotations_trainval2017.zip') as z:
            data = json.loads(z.read('annotations/instances_val2017.json'))
        keep = set(ids)
        save(truth_path, {'images': [i for i in data['images'] if i['id'] in keep], 'categories': data['categories'],
                          'annotations': [a for a in data['annotations'] if a['image_id'] in keep]})
    gt = CocoApi(str(truth_path))
    categories = sorted(gt.getCatIds())
    pipeline = Pipeline(args.engine, args.variant)
    records, boxes, segms = [], [], []
    for image_id, bgr in zip(ids, images):
        dets, _ = pipeline(bgr, args.mask_score)
        row = []
        for d in dets:
            x1, y1, x2, y2 = (float(v) for v in d['box'])
            category = categories[d['class_id']]
            boxes.append({'image_id': image_id, 'category_id': category, 'score': d['score'],
                          'bbox': [x1, y1, x2 - x1, y2 - y1]})
            item = {'class_id': d['class_id'], 'score': d['score'], 'box': [x1, y1, x2, y2]}
            if 'mask' in d:
                rle = mask_util.encode(np.asfortranarray(d['mask'].astype(np.uint8)))
                rle['counts'] = rle['counts'].decode()
                item['rle'] = rle
                segms.append({'image_id': image_id, 'category_id': category, 'score': d['score'],
                              'segmentation': rle})
            row.append(item)
        records.append({'image_id': image_id, 'detections': row})
    (out / 'detections.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    stats = {}
    for kind, results in (('bbox', boxes), ('segm', segms)):
        save(out / f'{kind}.json', results)
        evaluator = COCOeval(gt, gt.loadRes(str(out / f'{kind}.json')), kind)
        evaluator.params.imgIds = ids
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        stats[f'{kind}_AP'] = float(evaluator.stats[0])
        stats[f'{kind}_AP50'] = float(evaluator.stats[1])
    cup_anchor = []
    for r in records:
        annotations = [a for a in gt.imgToAnns[r['image_id']] if not a['iscrowd'] and a['category_id'] in (44, 47)]
        used = set()
        for d in sorted((d for d in r['detections'] if 'rle' in d and d['class_id'] in (39, 41)),
                        key=lambda d: -d['score']):
            options = [(box_iou(d['box'], [a['bbox'][0], a['bbox'][1], a['bbox'][0] + a['bbox'][2],
                                           a['bbox'][1] + a['bbox'][3]]), n) for n, a in enumerate(annotations)
                       if n not in used and a['category_id'] == categories[d['class_id']]]
            overlap, n = max(options, default=(0, -1))
            if overlap >= 0.5:
                used.add(n)
                mask = mask_util.decode(d['rle']).astype(bool)
                truth = gt.annToMask(annotations[n]).astype(bool)
                a1, a2 = contact_anchor(mask, d['box']), contact_anchor(truth, d['box'])
                cup_anchor.append({'mask_iou': mask_iou(mask, truth), 'anchor_px': math.dist(a1, a2)})
    stats['cup_bottle_matched'] = len(cup_anchor)
    stats['cup_bottle_mask_iou_median'] = float(np.median([c['mask_iou'] for c in cup_anchor]))
    stats['cup_bottle_anchor_px_median'] = float(np.median([c['anchor_px'] for c in cup_anchor]))
    reference = args.out / 'accuracy-e0/detections.jsonl'
    if name != 'e0' and reference.exists():
        stats['vs_e0'] = versus(reference, records, mask_util, box_iou, mask_iou)
    save(out / 'metrics.json', stats)
    print(json.dumps({'variant': name, **stats}, indent=2))


def versus(reference, records, mask_util, box_iou, mask_iou):
    """Detection-by-detection agreement: same count, same class, box IoU>=0.99, |score|<=1e-3, mask IoU."""
    base = {r['image_id']: r['detections'] for r in map(json.loads, reference.read_text().splitlines())}
    matched, total, box_diff, ious, mask_pairs = 0, 0, [], [], 0
    for r in records:
        ref, new = base[r['image_id']], r['detections']
        total += max(len(ref), len(new))
        used = set()
        for d in ref:
            options = [(box_iou(d['box'], e['box']), n) for n, e in enumerate(new)
                       if n not in used and e['class_id'] == d['class_id'] and abs(e['score'] - d['score']) <= 1e-3]
            overlap, n = max(options, default=(0, -1))
            if overlap >= 0.99:
                used.add(n)
                matched += 1
                box_diff.append(float(np.abs(np.subtract(d['box'], new[n]['box'])).max()))
                if 'rle' in d and 'rle' in new[n]:
                    mask_pairs += 1
                    ious.append(mask_iou(mask_util.decode(d['rle']).astype(bool),
                                         mask_util.decode(new[n]['rle']).astype(bool)))
    return {'matched': matched, 'max_detections': total, 'box_abs_diff_max_px': max(box_diff, default=0),
            'mask_pairs': mask_pairs, 'mask_iou_min': min(ious, default='NA'),
            'mask_iou_median': float(np.median(ious)) if ious else 'NA'}


def report(args):
    rows = []
    for variant in VARIANTS:
        bench_path = args.out / f'bench-{variant}/summary.json'
        if not bench_path.exists():
            continue
        b = json.loads(bench_path.read_text())
        row = {'variant': variant, **{f'{k}_{p}': b['stages_ms'][k][p] for k in ('post', 'total')
                                      for p in ('p50', 'p95', 'p99')},
               'decode_p50': b['stages_ms'].get('decode', {}).get('p50', 'NA'),
               'rss_mb': b['process_peak_rss_mb'], 'torch_gpu_mb': b['torch_peak_gpu_mb'],
               'tj_max': b['tegrastats']['tj_c']['max'] if b['tegrastats']['tj_c'] != 'NA' else 'NA'}
        acc = args.out / f'accuracy-{variant}/metrics.json'
        if acc.exists():
            a = json.loads(acc.read_text())
            row.update(bbox_AP=a['bbox_AP'], segm_AP=a['segm_AP'], anchor_px=a['cup_bottle_anchor_px_median'],
                       vs_e0_matched=f"{a['vs_e0']['matched']}/{a['vs_e0']['max_detections']}" if 'vs_e0' in a else 'ref',
                       vs_e0_mask_iou_min=a.get('vs_e0', {}).get('mask_iou_min', 'ref'))
        rows.append(row)
    save(args.out / 'report.json', {'rows': rows})
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != 'variant', k))
    (args.out / 'report.tsv').write_text('\t'.join(keys) + '\n' + ''.join(
        '\t'.join(str(r.get(k, '')) for k in keys) + '\n' for r in rows))
    print((args.out / 'report.tsv').read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('step', choices=('bench', 'accuracy', 'report'))
    parser.add_argument('--out', type=pathlib.Path, required=True)
    parser.add_argument('--engine', type=pathlib.Path)
    parser.add_argument('--manifest', type=pathlib.Path)
    parser.add_argument('--variant', choices=list(VARIANTS))
    parser.add_argument('--passes', type=int, default=3)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--mask-score', type=float, default=0.3,
                        help='<0.3 decodes masks for more detections (business variant, not an equivalent)')
    args = parser.parse_args()
    if args.step != 'report' and not (args.engine and args.manifest and args.variant):
        parser.error('--engine, --manifest and --variant are required')
    {'bench': bench, 'accuracy': accuracy, 'report': report}[args.step](args)


if __name__ == '__main__':
    main()
