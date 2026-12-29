"""Offline P3 ablation. Restore only the frozen YOLOv8n DFL integral Conv."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import onnx
from onnx import TensorProto, checker, numpy_helper

TARGET = '/model.22/dfl/conv/Conv'
NEXT = '/model.22/dfl/Reshape_1'
WEIGHT = 'model.22.dfl.conv.weight'
ACTIVATION = '/model.22/dfl/Transpose_1_output_0'
EXPECTED = {
    'split.json': 'f2265858c96f7e314ec188e00199de0c70b01d55700943bd8eed9cdaff56d38f',
    'float13.onnx': '87f9b0f16b55457b71491de92da353d61e9e90acee3e00e5e11c6f86119da641',
    'conv-qdq.onnx': '0d28121a2d6a8862fd9af6ae45325909874deda7d586d68701970fdd81ef43aa',
}
ORIGINAL = 'e4b6513441dd6ba0976b5ab2b9702811f5a2265342baa0aca0c082cffdea7940'


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def counts(graph):
    hist = Counter(n.op_type for n in graph.node)
    return dict(nodes=len(graph.node), initializers=len(graph.initializer),
                operators={k:hist[k] for k in ('Conv', 'QuantizeLinear', 'DequantizeLinear')})


def named(graph, name, op):
    found = [n for n in graph.node if n.name == name]
    check(len(found) == 1 and found[0].op_type == op and not found[0].domain, 'unexpected ' + name)
    return found[0]


def restore(control, candidate):
    """Return a detached candidate copy. Fail closed on a shared or ambiguous edge."""
    for model in (control, candidate):
        check([o.version for o in model.opset_import if not o.domain] == [13], 'expected opset 13')
        check(all(t.data_location != TensorProto.EXTERNAL for t in model.graph.initializer),
              'external data not supported')
        checker.check_model(model)
    variant = onnx.ModelProto()
    variant.CopyFrom(candidate)
    g = variant.graph
    ref = named(control.graph, TARGET, 'Conv')
    conv = named(g, TARGET, 'Conv')
    consumer = named(g, NEXT, 'Reshape')
    reshape = named(control.graph, NEXT, 'Reshape')
    check(list(ref.input) == [ACTIVATION, WEIGHT] and len(conv.input) == 2 and
          list(conv.output) == list(ref.output) == [TARGET+'_output_0'] and
          list(conv.attribute) == list(ref.attribute), 'unexpected DFL convolution')
    check(len(consumer.input) == 2 and reshape.input[0] == ref.output[0] and
          consumer.input[1] == reshape.input[1] and list(consumer.output) == list(reshape.output),
          'unexpected DFL reshape')
    source_weights = [t for t in control.graph.initializer if t.name == WEIGHT]
    check(len(source_weights) == 1 and source_weights[0].data_type == TensorProto.FLOAT and
          list(source_weights[0].dims) == [1,16,1,1] and
          numpy_helper.to_array(source_weights[0]).ravel().tolist() == list(range(16)),
          'expected floating DFL bin weights 0..15')

    produced = {x:n for n in g.node for x in n.output if x}
    init = {t.name:t for t in g.initializer}
    users = defaultdict(list)
    for node in g.node:
        for i, tensor in enumerate(node.input):
            users[tensor].append((node.name, i))
    exposed = {v.name for v in list(g.output) + list(g.input)}
    removed, constants = set(), set()

    def peel(tensor, op, user, port):
        node = produced.get(tensor)
        check(node is not None and node.op_type == op and not node.domain and
              len(node.input) == 3 and len(node.output) == 1, 'unexpected ' + op + ' edge')
        check(tensor not in exposed and users[tensor] == [(user.name, port)], 'shared QDQ edge')
        check(all(x in init for x in node.input[1:]), 'nonconstant quantization parameters')
        removed.add(tensor)
        constants.update(x for x in node.input if x in init)
        return node

    def pair(tensor, user, port, expected):
        dq = peel(tensor, 'DequantizeLinear', user, port)
        q = peel(dq.input[0], 'QuantizeLinear', dq, 0)
        check(q.input[0] == expected and list(q.input[1:]) == list(dq.input[1:]), 'mismatched QDQ pair')
        return q

    pair(conv.input[0], conv, 0, ACTIVATION)
    weights = peel(conv.input[1], 'DequantizeLinear', conv, 1)
    check(weights.input[0] in init and init[weights.input[0]].data_type == TensorProto.INT8 and
          list(init[weights.input[0]].dims) == [1,16,1,1], 'unexpected weight encoding')
    output_q = pair(consumer.input[0], consumer, 0, ref.output[0])
    check(users[ref.output[0]] == [(output_q.name, 0)] and ref.output[0] not in exposed and
          len(removed) == 5, 'ambiguous DFL output')

    conv.CopyFrom(ref)
    consumer.input[0] = ref.output[0]
    for i in reversed(range(len(g.node))):
        if any(x in removed for x in g.node[i].output):
            del g.node[i]
    # Remove only dead constants touched by this change. Retain shared scales and all other nodes.
    used = exposed | {x for n in g.node for x in n.input}
    dead = constants - used
    for i in reversed(range(len(g.initializer))):
        if g.initializer[i].name in dead:
            del g.initializer[i]
    if WEIGHT in init:
        check(init[WEIGHT] == source_weights[0], 'conflicting float initializer')
    else:
        g.initializer.append(source_weights[0])
    for i in reversed(range(len(g.value_info))):
        if g.value_info[i].name in removed | dead:
            del g.value_info[i]
    checker.check_model(variant)
    before, after = counts(candidate.graph), counts(g)
    check(before['nodes'] - after['nodes'] == 5 and
          all(before['operators'][k] - after['operators'][k] == delta for k,delta in
              [('Conv',0), ('QuantizeLinear',2), ('DequantizeLinear',3)]), 'unexpected operator change')
    return variant, dict(target=TARGET, consumer=NEXT, before=before, after=after,
                         removed_initializers=len(dead), restored_weight=WEIGHT,
                         float_weight_sha256=sha(source_weights[0].SerializeToString()))


def build(ptq, out):
    blobs = {name:(ptq/name).read_bytes() for name in EXPECTED}
    hashes = {name:sha(data) for name,data in blobs.items()}
    check(hashes == EXPECTED, 'frozen PTQ input digest mismatch')
    split = json.loads(blobs['split.json'])
    check(split['source_sha256'] == ORIGINAL and split['candidate_sha256'] == hashes['conv-qdq.onnx']
          and split['control_sha256'] == hashes['float13.onnx'], 'unrelated split')
    calibration, held = split['calibration'], split['held']
    check(len(set(calibration)) == len(calibration) == 32 and len(set(held)) == len(held) == 168
          and not set(calibration).intersection(held), 'invalid split')
    control = onnx.load_model_from_string(blobs['float13.onnx'])
    candidate = onnx.load_model_from_string(blobs['conv-qdq.onnx'])
    check(counts(candidate.graph)['operators'] == split['operators'], 'wrong operator inventory')
    model, report = restore(control, candidate)
    data = model.SerializeToString()
    checker.check_model(onnx.load_model_from_string(data))
    report.update(input_sha256=hashes, output_sha256=sha(data), bytes=len(data),
                  calibration=len(calibration), held=len(held), onnx=onnx.__version__,
                  script_sha256=sha(Path(__file__).read_bytes()),
                  scope='ONNX graph check only. No engine precision, AP or latency claim.')
    out.mkdir(parents=True, exist_ok=False)
    with (out/'dfl-float.onnx').open('xb') as stream:
        stream.write(data)
    with (out/'report.json').open('x', encoding='utf8', newline='\n') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--ptq', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(build(args.ptq, args.out)))
