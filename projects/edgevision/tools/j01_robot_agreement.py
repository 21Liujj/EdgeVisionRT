"""Paired detector disagreement on distinct anonymous J13 frames, without box labels."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from j01_ptq import digest
from j01_ptq_eval import predict
from yolo_reference import decode, letterbox, save

CLASSES = {39: "bottle", 41: "cup"}  # zero-based YOLO class indices, not COCO IDs


def detect(model, paths):
    results = []
    with predict(model) as run:
        for path in paths:
            data = path.read_bytes()
            if digest(data) != path.stem:
                raise ValueError("Expected anonymous SHA-256 image name")
            im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if im is None or im.shape != (384, 768, 3):
                raise ValueError("Expected J13 768x384 input")
            chw, geom = letterbox(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            output = run(chw[None].astype(np.float32) / np.float32(255))
            boxes = decode(output, geom)
            row = {label: sum(b[1] == c for b in boxes) for c, label in CLASSES.items()}
            # Track the strongest raw score and location separately, even below the display cutoff.
            scores = output.reshape(84, 8400)
            for c, label in CLASSES.items():
                anchor = int(scores[4+c].argmax())
                cx, cy, w, h = scores[:4, anchor]
                scale = geom["scale"]
                row[label + "_peak"] = dict(
                    score=float(scores[4+c, anchor]),
                    winner=int(scores[4:, anchor].argmax()),
                    xywh=[round(float(v), 1) for v in (
                        (cx-geom["left"])/scale, (cy-geom["top"])/scale, w/scale, h/scale)])
            results.append(row)
    return results


def compare(frames, reference, candidate, out):
    paths = sorted(frames.glob("*.jpg"))
    if len(paths) != 77:
        raise ValueError("Expected 77 distinct terminal images")
    if out.exists():
        raise FileExistsError(out)
    a, b = detect(reference, paths), detect(candidate, paths)
    results = {}
    for name in CLASSES.values():
        flags = [(x[name] > 0, y[name] > 0) for x, y in zip(a, b)]
        results[name] = dict(both=flags.count((True, True)), neither=flags.count((False, False)),
                             reference_only=flags.count((True, False)), candidate_only=flags.count((False, True)))
    save(out, dict(reference=digest(reference.read_bytes()), candidate=digest(candidate.read_bytes()),
                   input_set=digest("\n".join(p.stem for p in paths).encode()), frames=len(paths),
                   confidence=.25, summary=results,
                   rows=[dict(jpeg_digest16=p.stem[:16], reference=x, candidate=y)
                         for p, x, y in zip(paths, a, b)]))
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("frames", "reference", "candidate", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    compare(**vars(parser.parse_args()))
