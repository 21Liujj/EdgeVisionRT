"""Run official COCO bbox evaluation in category chunks to limit Jetson memory use."""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from j01_coco_full import ground, sha, FP16
from yolo_reference import save


def score(root, run, chunk):
    if chunk < 1 or chunk > 80:
        raise ValueError("Invalid category count")
    target = run / "coco.json"
    if target.exists():
        raise FileExistsError(target)
    ann, labels, categories = ground(root)
    info = json.loads((run / "inputs.json").read_bytes())
    predictions = run / "predictions.jsonl"
    if (info["engine_sha256"] != FP16 or info["results_sha256"] != sha(predictions)
            or info["annotations_sha256"] != sha(ann)):
        raise ValueError("Source mismatch")
    expected = sorted(i["id"] for i in labels["images"])
    total, all_precision, all_recall = 0, [], []
    gt = COCO(str(ann))
    del labels
    for start in range(0, len(categories), chunk):
        subset = categories[start:start+chunk]
        keep = set(subset)
        ids, dets = [], []
        with predictions.open() as stream:
            for line in stream:
                key, boxes = json.loads(line)
                ids.append(key)
                dets.extend(dict(image_id=key, category_id=c, score=s, bbox=box)
                            for c, s, *box in boxes if c in keep)
        if ids != expected or not dets:
            raise ValueError(f"Missing predictions in block {start}")
        total += len(dets)
        evaluator = COCOeval(gt, gt.loadRes(dets), "bbox")
        evaluator.params.catIds = subset
        evaluator.evaluate()
        evaluator.accumulate()
        # COCOeval accumulates each category independently when useCats=1.
        all_precision.append(evaluator.eval["precision"].copy())
        all_recall.append(evaluator.eval["recall"].copy())
        del evaluator, dets
        gc.collect()
        print(f"categories: {start+len(subset)}/80", flush=True)
    if total != info["predictions"] or info["images"] != len(expected):
        raise ValueError("Invalid totals")
    final = COCOeval(gt, iouType="bbox")
    final.params.catIds = categories
    final.eval = dict(precision=np.concatenate(all_precision, axis=2),
                      recall=np.concatenate(all_recall, axis=1))
    final.summarize()
    per_class = {}
    for i, key in enumerate(categories):
        scores = final.eval["precision"][:, :, i, 0, -1]
        per_class[gt.cats[key]["name"]] = float(scores[scores > -1].mean())
    save(target, dict(**info, chunk=chunk, categories=len(categories), stats=final.stats.tolist(),
                      AP=float(final.stats[0]), AP50=float(final.stats[1]),
                      AP75=float(final.stats[2]), AP_small=float(final.stats[3]), by_class=per_class))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--chunk", type=int, default=10)
    score(**vars(parser.parse_args()))
