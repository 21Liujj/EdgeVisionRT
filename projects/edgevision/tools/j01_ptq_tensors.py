"""J01 single-image CPU diagnostic. Compare ONNX node outputs, not TensorRT layers."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

LIMIT = 2_000_000_000
SHAPE = (1, 3, 640, 640)
BATCH = 12

if __name__ == '__main__':
    # Bound this diagnostic process only, including ORT, NumPy and temporary buffers.
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    if sys.platform.startswith('linux'):
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        if soft == resource.RLIM_INFINITY or soft > LIMIT:
            resource.setrlimit(resource.RLIMIT_AS, (LIMIT, hard))

import numpy as np
import onnx
import onnxruntime as ort

from j01_tensor_error import metrics, require

FLOATS = (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16, onnx.TensorProto.DOUBLE)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class Graph:
    def __init__(self, path):
        raw = path.read_bytes()
        self.sha = digest(raw)
        # The J01 exports are self-contained. Infer metadata without rewriting operators.
        self.model = onnx.shape_inference.infer_shapes(onnx.load_from_string(raw))
        g = self.model.graph
        self.opset = next(i.version for i in self.model.opset_import if i.domain in ('', 'ai.onnx'))
        self.types = {v.name: v.type.tensor_type.elem_type for v in [*g.input, *g.value_info, *g.output]}
        self.outputs = {v.name for v in g.output}
        self.producer = {}
        self.uses = defaultdict(list)
        self.convs = defaultdict(list)
        for node in g.node:
            for name in node.output:
                if name:
                    require(name not in self.producer, 'duplicate ONNX producer')
                    self.producer[name] = node
            if node.input:
                self.uses[node.input[0]].append(node)
            if node.op_type == 'Conv' and node.name:
                self.convs[node.name].append(node)

    def fetch(self, names, x):
        # Only expose one batch. Do not retain a full graph's activations across comparisons.
        outputs = self.model.graph.output
        original = len(outputs)
        try:
            for name in names:
                if name not in self.outputs:
                    outputs.append(onnx.helper.make_tensor_value_info(name, self.types[name], None))
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            options.enable_cpu_mem_arena = False
            options.enable_mem_pattern = False
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            session = ort.InferenceSession(self.model.SerializeToString(), sess_options=options,
                                           providers=['CPUExecutionProvider'])
            return session.run(names, {'images': x})
        finally:
            del outputs[original:]


def mapping(node, name, q):
    """Follow actual data edges, including an output renamed to keep a graph-output alias."""
    row = dict(reference_tensor=name)
    target = name
    producer = q.producer.get(name)
    if node.op_type == 'Conv':
        raw = name
        if producer is not None and producer.op_type == 'DequantizeLinear':
            quant = q.producer.get(producer.input[0])
            if quant is None or quant.op_type != 'QuantizeLinear':
                return dict(row, reason='NO_MATCHING_QUANTIZER')
            raw = quant.input[0]
        elif producer is None and node.name and len(q.convs[node.name]) == 1:
            raw = q.convs[node.name][0].output[0]
        conv = q.producer.get(raw)
        if conv is None or conv.op_type != 'Conv' or (node.name and conv.name != node.name):
            return dict(row, reason='UNMATCHED_CONV')
        row['conv_output'] = raw
        quantizers = [n for n in q.uses[raw] if n.op_type == 'QuantizeLinear']
        paths = [(n.output[0], d.output[0]) for n in quantizers for d in q.uses[n.output[0]]
                 if d.op_type == 'DequantizeLinear']
        if quantizers:
            if len(paths) != 1:
                return dict(row, reason='AMBIGUOUS_OR_MISSING_DQ')
            row['quantized_tensor'], target = paths[0]
            row['position'] = 'POST_QDQ'
        else:
            target = raw
            row['position'] = 'CONV_WITHOUT_OUTPUT_QDQ'
    elif producer is None:
        return dict(row, reason='MISSING_NAME')
    elif producer.op_type == node.op_type:
        row['position'] = 'SAME_NAME'
    elif producer.op_type == 'DequantizeLinear':
        row['position'] = 'SAME_NAME_DQ'
    else:
        return dict(row, reason='PRODUCER_CHANGED')
    row['candidate_tensor'] = target
    if q.types.get(target) not in FLOATS:
        row['reason'] = 'CANDIDATE_TYPE_UNKNOWN_OR_NOT_FLOAT'
    return row


def run(reference, candidate, input, out):
    if out.exists():
        raise FileExistsError(out)
    require(input.stat().st_size == 4 * int(np.prod(SHAPE)), 'expected one 1x3x640x640 float32 image')
    data = input.read_bytes()
    x = np.frombuffer(data, dtype='<f4').reshape(SHAPE)
    require(np.isfinite(x).all(), 'nonfinite input')
    ref, q = Graph(reference), Graph(candidate)
    require(any(n.op_type == 'QuantizeLinear' for n in q.model.graph.node), 'expected QDQ candidate')
    nodes, pending, tensors = [], [], {}
    skips = Counter()
    for i, node in enumerate(ref.model.graph.node):
        record = dict(node_index=i, node=node.name, op_type=node.op_type, outputs=[])
        nodes.append(record)
        for name in node.output:
            dtype = ref.types.get(name)
            if not name or dtype not in FLOATS:
                reason = 'REFERENCE_NON_FLOAT' if dtype else 'MISSING_NAME_OR_TYPE'
                row = dict(reference_tensor=name, reason=reason)
            else:
                row = mapping(node, name, q)
            record['outputs'].append(row)
            if 'reason' in row:
                skips[row['reason']] += 1
            else:
                pending.append(row)
        if not record['outputs']:
            record['reason'] = 'NO_OUTPUT'
    require(pending, 'no aligned floating outputs')
    for start in range(0, len(pending), BATCH):
        batch = pending[start:start + BATCH]
        a = ref.fetch([r['reference_tensor'] for r in batch], x)
        b = q.fetch([r['candidate_tensor'] for r in batch], x)
        for j, row in enumerate(batch):
            name = row['reference_tensor']
            if a[j].shape != b[j].shape:
                row.update(reason='SHAPE_MISMATCH', reference_shape=list(a[j].shape),
                           candidate_shape=list(b[j].shape))
                skips[row['reason']] += 1
            else:
                tensors[name] = metrics(name, a[j], b[j])
            a[j] = b[j] = None
    require(tensors, 'no shape-compatible tensors')
    for n in nodes:
        n['compared_outputs'] = sum('reason' not in r for r in n['outputs'])
    coverage = dict(nodes=len(nodes), compared_nodes=sum(n['compared_outputs'] > 0 for n in nodes),
                    compared_tensors=len(tensors), skipped_outputs=dict(skips),
                    conv_nodes=sum(n['op_type'] == 'Conv' for n in nodes),
                    post_qdq_convs=sum(r.get('position') == 'POST_QDQ' and 'reason' not in r for r in pending))
    report = dict(provider='CPUExecutionProvider', optimization='ORT_DISABLE_ALL',
                  scope='One input, cumulative ONNX output errors. No latency or saturation measurements.',
                  onnx=onnx.__version__, ort=ort.__version__, numpy=np.__version__,
                  sample=input.name, input_sha256=digest(data), input_shape=SHAPE,
                  reference_sha256=ref.sha, candidate_sha256=q.sha,
                  reference_opset=ref.opset, candidate_opset=q.opset,
                  coverage=coverage, nodes=nodes, tensors=tensors)
    payload = json.dumps(report, indent=2, allow_nan=False)
    with out.open('x', encoding='utf-8') as stream:
        stream.write(payload + '\n')
    print(json.dumps(coverage))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('reference', 'candidate', 'input', 'out'):
        parser.add_argument('--' + arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
