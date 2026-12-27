"""COCO val2017 full-frame detection baseline. Only the locked FP16 engine."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from j01_ptq_eval import predict
from yolo_reference import decode, letterbox, save

FP16 = "2925e839f38ff81f186db6284e6e369c23399fdd50914b10526fd8a8c0474519"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ground(root):
    ann = root / "annotations/instances_val2017.json"
    labels = json.loads(ann.read_bytes())
    categories = sorted(x["id"] for x in labels["categories"])
    if len(labels["images"]) != 5000 or len(set(categories)) != 80:
        raise ValueError("Expected COCO val2017")
    return ann, labels, categories


def infer(model, root, out):
    if sha(model) != FP16:
        raise ValueError("Expected original M3 FP16 engine")
    ann, labels, categories = ground(root)
    cv2.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    pixels = hashlib.sha256()
    count = 0
    with predict(model) as engine, (out / "predictions.jsonl").open("x") as stream:
        for i, row in enumerate(sorted(labels["images"], key=lambda r: r["id"]), 1):
            path = root / "val2017" / f"{row['id']:012}.jpg"
            buf = path.read_bytes()
            im = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
            if im is None or im.shape != (row["height"], row["width"], 3):
                raise ValueError(f"Image size mismatch: {path.name}")
            data, geom = letterbox(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            pixels.update(hashlib.sha256(data.tobytes()).digest())
            output = engine(data[None].astype(np.float32) / np.float32(255))
            boxes = decode(output, geom, .001, True)
            results = [[categories[c], s, x, y, r-x, b-y] for _, c, s, x, y, r, b in boxes]
            count += len(boxes)
            stream.write(json.dumps([row["id"], results], allow_nan=False, separators=(",", ":"))+"\n")
            if i % 250 == 0:
                stream.flush()
                print(i, count, round(time.monotonic()-start, 1), flush=True)
    save(out / "inputs.json", dict(images=i, predictions=count, opencv=cv2.__version__,
         engine_sha256=FP16, annotations_sha256=sha(ann), input_digest=pixels.hexdigest(),
         results_sha256=sha(out / "predictions.jsonl")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "root", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    infer(**vars(parser.parse_args()))
