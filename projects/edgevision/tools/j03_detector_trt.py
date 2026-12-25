#!/usr/bin/env python3
"""Run the RTMDet-nano hand detector on TensorRT by cutting the graph before its NMS.

export  extract the static subgraph (boxes, scores), build the FP16 engine
verify  compare TensorRT + external NMS against the original end-to-end ONNX (ORT CPU)
"""
import argparse
import json
import pathlib
import sys
import time
import zipfile

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'perception'))
from j03_pose import Runner, box_iou, hand_detect, nms
from yolo_reference import save, sha

NMS_IOU, NMS_SCORE, NMS_MAX, KEEP = 0.6, 0.05, 200, 100
BOXES, SCORES = '1462', '1465'


class SubgraphDetector:
    """Same output contract as the end-to-end ONNX: {'dets': (1,N,5)} in 320-input pixels."""

    def __init__(self, engine_path):
        from edgevision_perception.trt_runner import Engine
        self.engine = Engine(engine_path)
        self.label = f'TensorRT FP16 (pre-NMS subgraph) + NumPy NMS, engine sha256={sha(engine_path)[:16]}'

    def __call__(self, x):
        out = self.engine({'input': x})
        boxes, scores = out[BOXES][0], out[SCORES][0, 0]
        keep = np.flatnonzero(scores > NMS_SCORE)
        keep = keep[np.argsort(-scores[keep], kind='stable')]
        keep = keep[nms(boxes[keep], scores[keep], NMS_IOU)][:min(NMS_MAX, KEEP)]
        dets = np.concatenate([boxes[keep], scores[keep, None]], 1)
        return {'dets': dets[None].astype(np.float32)}


def export(args):
    import onnx
    from edgevision_perception.trt_runner import build
    args.out.mkdir(parents=True, exist_ok=True)
    subgraph = args.out / 'rtmdet_nano_hand_pre_nms.onnx'
    if subgraph.exists():
        raise SystemExit('SUBGRAPH_EXISTS')
    onnx.utils.extract_model(str(args.onnx), str(subgraph), ['input'], [BOXES, SCORES])
    engine = build(subgraph, args.out / 'rtmdet_nano_hand_pre_nms.fp16.engine', fp16=True)
    save(args.out / 'export.json', {'source_sha256': sha(args.onnx), 'subgraph_sha256': sha(subgraph),
                                    'engine_sha256': sha(engine), 'cut': [BOXES, SCORES],
                                    'external_nms': {'iou': NMS_IOU, 'score': NMS_SCORE, 'max': NMS_MAX,
                                                     'keep': KEEP}})
    print('EXPORTED', engine)


def verify(args):
    reference = Runner(args.onnx, 'ort-cpu', args.out)
    target = SubgraphDetector(args.out / 'rtmdet_nano_hand_pre_nms.fp16.engine')
    ids = sorted({h['image_id'] for h in json.loads(args.selection.read_text())['hands']})[:args.images]
    rows, ref_ms, trt_ms = [], [], []
    with zipfile.ZipFile(pathlib.Path.home() / 'jetson-deploy-lab/data/coco/downloads/val2017.zip') as z:
        for image_id in ids:
            image = cv2.imdecode(np.frombuffer(z.read(f'val2017/{image_id:012d}.jpg'), np.uint8), 1)
            start = time.perf_counter()
            a = hand_detect(reference, image, conf=0.1)
            ref_ms.append((time.perf_counter() - start) * 1000)
            start = time.perf_counter()
            b = hand_detect(target, image, conf=0.1)
            trt_ms.append((time.perf_counter() - start) * 1000)
            used = set()
            matched = 0
            for d in a:
                options = [(box_iou(d['box'], e['box']), n) for n, e in enumerate(b) if n not in used]
                overlap, n = max(options, default=(0, -1))
                if overlap >= 0.95 and abs(d['score'] - b[n]['score']) <= 0.02:
                    used.add(n)
                    matched += 1
            rows.append((len(a), len(b), matched))
    total_a, total_b, matched = (sum(r[k] for r in rows) for k in range(3))
    report = {'images': len(ids), 'conf': 0.1, 'ort_boxes': total_a, 'trt_boxes': total_b, 'matched_iou095': matched,
              'match_fraction': matched / max(total_a, total_b, 1),
              'ort_cpu_ms_p50': float(np.median(ref_ms[3:])), 'ort_cpu_ms_p95': float(np.quantile(ref_ms[3:], .95)),
              'trt_ms_p50': float(np.median(trt_ms[3:])), 'trt_ms_p95': float(np.quantile(trt_ms[3:], .95)),
              'note': 'timings include resize, normalisation and NMS'}
    save(args.out / 'verify.json', report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('step', choices=('export', 'verify'))
    parser.add_argument('--onnx', type=pathlib.Path, required=True)
    parser.add_argument('--out', type=pathlib.Path, required=True)
    parser.add_argument('--selection', type=pathlib.Path)
    parser.add_argument('--images', type=int, default=200)
    args = parser.parse_args()
    {'export': export, 'verify': verify}[args.step](args)


if __name__ == '__main__':
    main()
