"""Structured FFN pruning of an exported Qwen3-VL-2B visual tower, offline only."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def channels(w1, b1, w2, keep):
    n = len(b1)
    check(w1.ndim == 2 and w1.shape[0] == n and w2.shape == w1.T.shape
          and b1.shape == (n,) and 0 < keep < n, 'invalid FFN dimensions or keep')
    # Accumulate in float64 to avoid FP16 overflow. Ties favor lower channel indices.
    left = np.square(w1, dtype=np.float32).sum(axis=1, dtype=np.float64)
    right = np.square(w2, dtype=np.float32).sum(axis=0, dtype=np.float64)
    scores = np.sqrt(left + np.square(b1, dtype=np.float64)) * np.sqrt(right)
    check(np.isfinite(scores).all(), 'non-finite FFN')
    return np.sort(np.argsort(-scores, kind='stable')[:keep]).astype('<u4')


def region(tensor):
    attrs = {x.key: x.value for x in tensor.external_data}
    check(attrs.get('location') == 'model.onnx.data', 'unexpected external location: ' + tensor.name)
    start, length = int(attrs.get('offset', 0)), int(attrs['length'])
    check(start >= 0 and length > 0, 'invalid external range')
    return start, length


def read_fp16(tensor, src):
    if tensor.external_data:
        start, length = region(tensor)
        src.seek(start)
        raw = src.read(length)
        check(len(raw) == length, 'truncated tensor: ' + tensor.name)
    else:
        raw = tensor.raw_data
    return np.frombuffer(raw, dtype='<f2').reshape(tuple(tensor.dims))


def rewrite(model, src, dst, keep, layers=24, width=1024, intermediate=4096):
    import onnx
    tensors = {t.name: t for t in model.graph.initializer}
    check(len(tensors) == len(model.graph.initializer), 'duplicate initializer')
    gemms = {n.input[1] for n in model.graph.node if n.op_type == 'Gemm' and
             any(a.name == 'transB' and a.i == 1 for a in n.attribute)}
    cuts, records = {}, []
    for i in range(layers):
        block = f'blocks.{i}.mlp.'
        params = []
        for suffix, shape in [('linear_fc1.weight', (intermediate, width)),
                              ('linear_fc1.bias', (intermediate,)),
                              ('linear_fc2.weight', (width, intermediate))]:
            key = block + suffix
            matches = [t for name, t in tensors.items() if name == key or name.endswith('.' + key)]
            check(len(matches) == 1, 'missing or ambiguous ' + key)
            t = matches[0]
            check(t.data_type == onnx.TensorProto.FLOAT16 and tuple(t.dims) == shape, 'bad tensor ' + key)
            check(len(shape) == 1 or t.name in gemms, 'expected Gemm transB=1: ' + key)
            params.append(t)
        ids = channels(*(read_fp16(t, src) for t in params), keep)
        shapes = {}
        for t, axis in zip(params, (0, 0, 1)):
            new = list(t.dims)
            new[axis] = keep
            shapes[t.name] = dict(before=list(t.dims), after=new)
            cuts[t.name] = (axis, ids)
        records.append(dict(block=i, kept_indices_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                            shapes=shapes))

    for t in model.graph.initializer:
        raw = None
        if t.name in cuts:
            axis, ids = cuts[t.name]
            raw = np.take(read_fp16(t, src), ids, axis=axis).tobytes()
            t.dims[axis] = keep
        if not t.external_data:
            if raw is not None:
                t.raw_data = raw
            continue
        offset, length = region(t)
        dst.write(b'\0' * (-dst.tell() % 64))
        start = dst.tell()
        if raw is not None:
            dst.write(raw)
        else:
            src.seek(offset)
            while length:
                chunk = src.read(min(length, 1 << 20))
                check(chunk, 'truncated external data: ' + t.name)
                dst.write(chunk)
                length -= len(chunk)
        del t.external_data[:]
        for k, v in [('location', 'model.onnx.data'), ('offset', start), ('length', dst.tell() - start)]:
            t.external_data.add(key=k, value=str(v))
    # Discard stale inferred intermediate shapes, preserving public IO and all node attributes.
    del model.graph.value_info[:]
    return records


def prune(source, out, keep):
    import onnx
    check(0 < keep < 4096, 'keep must be in 1..4095')
    names = ['model.onnx', 'model.onnx.data', 'config.json', 'preprocessor_config.json']
    check(not out.exists(), 'output already exists')
    check(not out.resolve().is_relative_to(source.resolve()), 'output must be outside source')
    config = json.loads((source / 'config.json').read_text(encoding='utf-8'))
    check(config['vision_config']['intermediate_size'] == 4096, 'unexpected vision_config')
    config['vision_config']['intermediate_size'] = keep
    model = onnx.load(str(source / 'model.onnx'), load_external_data=False)
    before = {name: digest(source / name) for name in names}
    out.mkdir(parents=True, exist_ok=False)
    with (source / 'model.onnx.data').open('rb') as src, (out / 'model.onnx.data').open('xb') as dst:
        records = rewrite(model, src, dst, keep)
    (out / 'model.onnx').write_bytes(model.SerializeToString())
    (out / 'config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    shutil.copyfile(source / 'preprocessor_config.json', out / 'preprocessor_config.json')
    report = dict(keep=keep, original=4096, removed_parameters=24 * (4096 - keep) * (2 * 1024 + 1),
                  criterion='L2(fc1 row with bias) * L2(fc2 column)', indices='sorted uint32 little-endian',
                  layers=records, source_sha256=before, onnx_version=onnx.__version__,
                  output_sha256={name: digest(out / name) for name in names}, checker='PASS')
    try:
        onnx.checker.check_model(str(out / 'model.onnx'))
    except onnx.checker.ValidationError as exc:
        report.update(checker='FAILED', checker_error=str(exc)[:1024])
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--keep', type=int, default=3584)
    args = parser.parse_args()
    result = prune(args.source, args.out, args.keep)
    print(json.dumps({k: v for k, v in result.items() if k != 'layers'}))
    raise SystemExit(0 if result['checker'] == 'PASS' else 2)
