"""Quality-only paired evaluation of J01 engines. Timing is measured separately."""
import argparse
from contextlib import contextmanager
import ctypes as ct
import json
from pathlib import Path

import numpy as np

from j01_ptq import digest, image, split
from yolo_reference import coco_evaluate, decode, save


def check(ok, what):
    if not ok:
        raise ValueError(what)


@contextmanager
def predict(path):
    if path.suffix == ".onnx":
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(path), sess_options=options,
                                       providers=["CPUExecutionProvider"])
        yield lambda x: session.run(["output0"], {"images": x})[0]
        return

    import tensorrt as trt
    log = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(log)
    engine = runtime.deserialize_cuda_engine(path.read_bytes())
    check(engine is not None and engine.num_io_tensors == 2, "engine")
    check(engine.get_tensor_mode("images") == trt.TensorIOMode.INPUT and
          engine.get_tensor_mode("output0") == trt.TensorIOMode.OUTPUT, "names")
    ctx = engine.create_execution_context()
    rt = ct.CDLL("libcudart.so.12")
    pointers = {}

    def cuda(fn, *args):
        rc = fn(*args)
        if rc:
            raise RuntimeError(f"{fn.__name__} returned {rc}")

    try:
        for name, shape in [("images", (1, 3, 640, 640)), ("output0", (1, 84, 8400))]:
            check(tuple(engine.get_tensor_shape(name)) == shape and
                  engine.get_tensor_dtype(name) == trt.float32 and
                  engine.get_tensor_format(name) == trt.TensorFormat.LINEAR, name)
            ptr = ct.c_void_p()
            cuda(rt.cudaMalloc, ct.byref(ptr), ct.c_size_t(4 * int(np.prod(shape))))
            pointers[name] = ptr
        bindings = [pointers[engine.get_tensor_name(i)].value for i in range(2)]

        def infer(x):
            check(x.shape == (1, 3, 640, 640) and x.dtype == np.float32 and
                  x.flags.c_contiguous, "bad input tensor")
            y = np.empty((1, 84, 8400), dtype=np.float32)
            cuda(rt.cudaMemcpy, pointers["images"], ct.c_void_p(x.ctypes.data), ct.c_size_t(x.nbytes), 1)
            check(ctx.execute_v2(bindings), "TensorRT execution failed")
            cuda(rt.cudaMemcpy, ct.c_void_p(y.ctypes.data), pointers["output0"], ct.c_size_t(y.nbytes), 2)
            return y
        yield infer
    finally:
        for ptr in pointers.values():
            cuda(rt.cudaFree, ptr)


def evaluate(model, corpus, truth, out):
    _, rows = split(corpus)
    labels = json.loads(truth.read_bytes())
    ids = {r["image_id"] for r in rows}
    labels["images"] = [r for r in labels["images"] if r["id"] in ids]
    labels["annotations"] = [r for r in labels["annotations"] if r["image_id"] in ids]
    check(len(labels["images"]) == len(ids) == 168 and
          {r["id"] for r in labels["images"]} == ids, "truth mismatch")
    dims = {r["id"]: (r["width"], r["height"]) for r in labels["images"]}
    out.mkdir(parents=True, exist_ok=False)
    save(out / "instances_subset.json", labels)
    results, hashes = [], {}
    with predict(model) as run:
        for row in rows:
            key = row["image_id"]
            check(dims[key] == (row["width"], row["height"]), "size mismatch")
            y = run(image(corpus, row))
            results.append(dict(image_id=key, evaluation=decode(y, row, .001, True)))
            hashes[key] = digest(y.tobytes())
    metrics = coco_evaluate(out, results, "held")
    save(out / "run.json", dict(model=digest(model.read_bytes()), truth=digest(truth.read_bytes()),
                                outputs=hashes, metrics=metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "corpus", "truth", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    evaluate(**vars(parser.parse_args()))
