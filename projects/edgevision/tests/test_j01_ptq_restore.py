"""Tiny generated ONNX graphs only. No production model or GPU needed."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
try:
    import numpy as np
    import onnx
    from onnx import helper as h, numpy_helper, TensorProto as T
    from onnx.reference import ReferenceEvaluator
    from onnx.utils import Extractor
    import j01_ptq_restore as tool
except ImportError as exc:
    print('SKIP:', exc)
    raise SystemExit(77)


def fixture(quantized):
    nodes, initializers = [], []
    def op(kind, inputs, output, name=None, **attrs):
        nodes.append(h.make_node(kind, inputs, [output], name=name or output, **attrs))
    def add(name, data):
        initializers.append(numpy_helper.from_array(data, name))
    def qdq(source, tag):
        op('QuantizeLinear', [source, 'scale', 'zero'], tag+'q')
        op('DequantizeLinear', [tag+'q', 'scale', 'zero'], tag+'dq')
        return tag+'dq'

    add('shape', np.array([1,4,2], dtype=np.int64))
    add('scale', np.array(0.125, dtype=np.float32))
    add('zero', np.array(0, dtype=np.int8))
    op('Transpose', ['x'], tool.ACTIVATION, 'before', perm=[0,3,1,2])
    # A second branch shares activation quantization parameters but no QDQ outputs.
    qdq('x', 'side')
    bins = np.arange(16, dtype=np.float32).reshape(1,16,1,1)
    if quantized:
        add('wi', (bins * 8).astype(np.int8))
        add('ws', np.array([0.125], dtype=np.float32))
        add('wz', np.array([0], dtype=np.int8))
        op('DequantizeLinear', ['wi','ws','wz'], 'wdq', axis=0)
        inputs = [qdq(tool.ACTIVATION, 'in'), 'wdq']
    else:
        add(tool.WEIGHT, bins)
        inputs = [tool.ACTIVATION, tool.WEIGHT]
    output = tool.TARGET+'_output_0'
    op('Conv', inputs, output, tool.TARGET, kernel_shape=[1,1])
    op('Reshape', [qdq(output, 'out') if quantized else output, 'shape'], 'result', tool.NEXT)
    x = h.make_tensor_value_info('x', T.FLOAT, [1,4,2,16])
    y = h.make_tensor_value_info('result', T.FLOAT, [1,4,2])
    side = h.make_tensor_value_info('sidedq', T.FLOAT, [1,4,2,16])
    graph = h.make_graph(nodes, 'dfl', [x], [y, side], initializers)
    if quantized:
        graph.value_info.append(h.make_tensor_value_info('outdq', T.FLOAT, [1,1,4,2]))
    return h.make_model(graph, opset_imports=[h.make_opsetid('',13)])


class Restore(unittest.TestCase):
    def setUp(self):
        self.fp, self.q = fixture(False), fixture(True)

    def test_restore_only_selected_edges_retain_shared_parameters(self):
        originals = [x.SerializeToString() for x in (self.fp,self.q)]
        variant, summary = tool.restore(self.fp, self.q)
        self.assertEqual(originals, [x.SerializeToString() for x in (self.fp,self.q)])
        self.assertEqual(summary['after'], tool.counts(self.fp.graph))
        self.assertEqual(summary['removed_initializers'], 3)
        self.assertEqual({t.name for t in variant.graph.initializer}, {'scale','zero','shape',tool.WEIGHT})
        self.assertFalse(variant.graph.value_info)
        self.assertEqual(list(variant.graph.node), list(self.fp.graph.node))
        onnx.checker.check_model(variant, full_check=True)
        values = np.arange(128, dtype=np.float32).reshape(1,4,2,16) / 500
        # ONNX 1.17 ReferenceEvaluator lacks opset-13 DQ. The side branch was
        # checked byte-for-byte above, execute only the restored DFL branch.
        def integral(model):
            branch = Extractor(model).extract_model(['x'], ['result'])
            return ReferenceEvaluator(branch).run(None, {'x':values})[0]
        actual = integral(variant)
        np.testing.assert_array_equal(actual, integral(self.fp))
        np.testing.assert_allclose(actual, np.sum(values*np.arange(16), axis=-1), rtol=1e-6)

    def test_shared_or_exported_edge_rejected(self):
        for edge in ['indq', 'outdq', 'wdq', tool.TARGET+'_output_0']:
            with self.subTest(edge=edge):
                q = fixture(True)
                q.graph.output.append(h.make_tensor_value_info(edge, T.FLOAT, [1,1,4,2]))
                with self.assertRaisesRegex(ValueError, 'shared|ambiguous'):
                    tool.restore(self.fp,q)

    def test_mismatched_weights_opset_and_node_identity(self):
        weight = next(t for t in self.fp.graph.initializer if t.name == tool.WEIGHT)
        weight.CopyFrom(numpy_helper.from_array(np.zeros((1,16,1,1), np.float32), tool.WEIGHT))
        with self.assertRaisesRegex(ValueError, 'bin weights'):
            tool.restore(self.fp,self.q)
        self.fp = fixture(False)
        self.fp.opset_import[0].version = 12
        with self.assertRaisesRegex(ValueError, 'opset'):
            tool.restore(self.fp,self.q)
        tool.named(self.q.graph, tool.NEXT, 'Reshape').name = 'other'
        with self.assertRaisesRegex(ValueError, 'unexpected'):
            tool.restore(fixture(False),self.q)

    def test_wrong_quantization_scales_or_passthrough(self):
        tool.named(self.q.graph, 'outdq', 'DequantizeLinear').input[1] = 'ws'
        with self.assertRaisesRegex(ValueError, 'mismatched'):
            tool.restore(self.fp,self.q)
        self.q = fixture(True)
        tool.named(self.q.graph, tool.TARGET, 'Conv').input[0] = tool.ACTIVATION
        with self.assertRaisesRegex(ValueError, 'unexpected'):
            tool.restore(self.fp,self.q)

    def test_locked_files_split_and_exclusive_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            dest = path/'new'
            fp = self.fp.SerializeToString()
            q = self.q.SerializeToString()
            (path/'float13.onnx').write_bytes(fp)
            (path/'conv-qdq.onnx').write_bytes(q)
            meta = dict(source_sha256=tool.ORIGINAL, candidate_sha256=tool.sha(q), control_sha256=tool.sha(fp),
                        calibration=list(range(32)), held=list(range(32,200)),
                        operators=tool.counts(self.q.graph)['operators'])
            def manifest():
                (path/'split.json').write_text(json.dumps(meta))
                return {k:tool.sha((path/k).read_bytes()) for k in tool.EXPECTED}
            hashes = manifest()
            with self.assertRaisesRegex(ValueError, 'digest'):
                tool.build(path,dest)
            self.assertFalse(dest.exists())
            with patch.object(tool, 'EXPECTED', hashes):
                result = tool.build(path,dest)
                self.assertEqual(result['output_sha256'], tool.sha((dest/'dfl-float.onnx').read_bytes()))
                self.assertEqual(result, json.loads((dest/'report.json').read_bytes()))
                self.assertNotIn(str(path), json.dumps(result))
                with self.assertRaises(FileExistsError):
                    tool.build(path,dest)
            meta['held'][0] = 1
            with patch.object(tool, 'EXPECTED', manifest()), self.assertRaisesRegex(ValueError, 'split'):
                tool.build(path,path/'blocked')
            self.assertFalse((path/'blocked').exists())


if __name__ == '__main__':
    unittest.main()
