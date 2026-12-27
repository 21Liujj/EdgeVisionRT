"""Small deterministic J01 PTQ diagnostic, separate from the full COCO benchmark."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

MODEL = "e4b6513441dd6ba0976b5ab2b9702811f5a2265342baa0aca0c082cffdea7940"


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def split(corpus):
    rows = json.loads((corpus / "input-manifest.json").read_bytes())["records"]
    coco = [r for r in rows if r["kind"] == "coco"]
    if len(coco) != 200 or len({r["image_id"] for r in coco}) != 200:
        raise ValueError("Expected 200 unique M3 COCO inputs")
    # Keep the existing 20 fixed COCO examples available for tensor checks.
    candidates = sorted((r for r in coco if not r["fixed"]), key=lambda r: r["u8_sha256"])
    if len(candidates) != 180:
        raise ValueError("Unexpected fixed group")
    calib = candidates[:32]
    ids = {r["image_id"] for r in calib}
    return calib, [r for r in coco if r["image_id"] not in ids]


def image(corpus, row):
    data = (corpus / "corpus" / f"{row['image_id']}.u8").read_bytes()
    x = np.frombuffer(data, np.uint8).astype(np.float32).reshape(1, 3, 640, 640) / np.float32(255)
    if digest(data) != row["u8_sha256"] or digest(x.tobytes()) != row["f32_sha256"]:
        raise ValueError("M3 pixels changed")
    return x


def build(model, corpus, out):
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static)

    if digest(model.read_bytes()) != MODEL:
        raise ValueError("Unexpected ONNX model")
    calib, held = split(corpus)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.rows = iter(calib)

        def get_next(self):
            row = next(self.rows, None)
            return None if row is None else {"images": image(corpus, row)}

    out.mkdir(parents=True, exist_ok=False)
    target = out / "conv-qdq.onnx"
    # Per-channel DequantizeLinear requires the axis attribute from opset 13.
    # Use ONNX conversion (not a version edit), and keep this FP32 control.
    control = out / "float13.onnx"
    upgraded = onnx.version_converter.convert_version(onnx.load(str(model)), 13)
    onnx.checker.check_model(upgraded)
    onnx.save(upgraded, str(control))
    quantize_static(str(control), str(target), Reader(), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    op_types_to_quantize=["Conv"], calibrate_method=CalibrationMethod.MinMax,
                    # TensorRT 10.3 cannot import ORT's INT32 bias DQ nodes.
                    extra_options={"ActivationSymmetric": True, "WeightSymmetric": True,
                                   "QuantizeBias": False})
    onnx.checker.check_model(str(target))
    graph = onnx.load(str(target)).graph
    results = dict(onnx=onnx.__version__, ort=ort.__version__, source_sha256=MODEL,
                   control_sha256=digest(control.read_bytes()), candidate_sha256=digest(target.read_bytes()),
                   calibration=[r["image_id"] for r in calib], held=[r["image_id"] for r in held],
                   operators={op: sum(n.op_type == op for n in graph.node)
                              for op in ("Conv", "QuantizeLinear", "DequantizeLinear")})
    (out / "split.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    print(results["operators"], results["candidate_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "corpus", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    build(**vars(parser.parse_args()))
