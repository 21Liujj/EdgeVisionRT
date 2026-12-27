"""Small CPU fixtures for the Qwen visual FFN graph rewrite."""
import io
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from j10_prune_visual import channels, rewrite

try:
    import onnx
except ImportError:
    onnx = None


class PruneTest(unittest.TestCase):
    def setUp(self):
        self.w = np.array([[1, 0], [2, 0], [0, 0], [3, 4]], dtype='<f2')
        self.b = np.array([0, 0, 6, 0], dtype='<f2')
        self.v = np.array([[1, 0, 1, 0], [0, 4, 0, 1]], dtype='<f2')

    def test_bias_projection_and_order(self):
        # Scores 1, 8, 6, 5. Retain original ordering, not descending scores.
        self.assertEqual(channels(self.w, self.b, self.v, 2).tolist(), [1, 2])
        self.b[0] = 400
        self.assertEqual(channels(self.w, self.b, self.v, 2).tolist(), [0, 1])
        self.assertEqual(channels(self.w, self.b, self.v * 0, 2).tolist(), [0, 1])

    def test_fail_closed(self):
        for keep in (0, 4):
            with self.assertRaises(ValueError):
                channels(self.w, self.b, self.v, keep)
        self.w[0, 0] = np.nan
        with self.assertRaises(ValueError):
            channels(self.w, self.b, self.v, 2)

    @unittest.skipUnless(onnx, 'ONNX required for graph fixture')
    def test_external_roundtrip(self):
        h = onnx.helper
        names = ['blocks.0.mlp.' + s for s in ('linear_fc1.weight', 'linear_fc1.bias',
                                               'linear_fc2.weight', 'linear_fc2.bias')]
        arrays = [self.w, self.b, self.v, np.array([1, 2], dtype='<f2')]
        tensors = [onnx.numpy_helper.from_array(a, name=n) for a, n in zip(arrays, names)]
        nodes = [h.make_node('Gemm', ['x', *names[:2]], ['z'], transB=1),
                 h.make_node('Gemm', ['z', *names[2:]], ['y'], transB=1)]
        def info(name, width):
            return h.make_tensor_value_info(name, onnx.TensorProto.FLOAT16, [1, width])
        model = h.make_model(h.make_graph(nodes, 'tiny', [info('x', 2)], [info('y', 2)], tensors,
                                          value_info=[info('z', 4)]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.onnx'
            onnx.save_model(model, str(path), save_as_external_data=True,
                            location='model.onnx.data', size_threshold=0)
            model = onnx.load(str(path), load_external_data=False)
            data = path.with_suffix('.onnx.data')
            out = io.BytesIO()
            report = rewrite(model, io.BytesIO(data.read_bytes()), out, 2, layers=1, width=2, intermediate=4)
            data.write_bytes(out.getvalue())
            path.write_bytes(model.SerializeToString())
            # The native ONNX checker crashes on some Windows distributions.
            # Exercise the deployment path on Linux and verify all tensors everywhere.
            if sys.platform != 'win32':
                onnx.checker.check_model(str(path))
            loaded = onnx.load(str(path))
            self.assertEqual(len(loaded.graph.value_info), 0)
            self.assertEqual(len(report), 1)
            expected = [self.w[1:3], self.b[1:3], self.v[:, 1:3], arrays[-1]]
            for tensor, values in zip(loaded.graph.initializer, expected):
                np.testing.assert_array_equal(onnx.numpy_helper.to_array(tensor), values)


if __name__ == '__main__':
    unittest.main()
