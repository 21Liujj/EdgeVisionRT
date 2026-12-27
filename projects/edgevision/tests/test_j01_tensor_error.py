"""Synthetic numerical and binding checks only. No model execution."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import j01_tensor_error as tool


class TensorErrorTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a, self.b, self.out = (Path(tmp.name) / name for name in ('a.npz', 'b.npz', 'result.json'))
        self.meta = dict(__sample_id__='fixture', __input_sha256__='a' * 64)
        self.ref = dict(self.meta, __kind__='reference', x=np.array([3., 4.], np.float32))
        self.dq = dict(self.meta, __kind__='dequantized', x=np.array([3., 0.], np.float16))
        np.savez(self.a, **self.ref)

    def test_metrics_and_no_overwrite(self):
        np.savez(self.b, **self.dq)
        result = tool.run(self.a, self.b, self.out)
        self.assertEqual(result, json.loads(self.out.read_bytes()))
        m = result['tensors']['x']
        self.assertEqual((m['shape'], m['mae'], m['max_abs_error']), ([2], 2., 4.))
        self.assertAlmostEqual(m['p99_abs_error'], 3.96)
        self.assertAlmostEqual(m['cosine'], 0.6)
        self.assertAlmostEqual(m['sqnr_db'], 20 * math.log10(5 / 4))
        with self.assertRaises(FileExistsError):
            tool.run(self.a, self.b, self.out)

    def test_sample_and_tensor_binding(self):
        for change in [dict(__kind__='reference'), dict(__sample_id__='other'),
                       dict(__input_sha256__='b' * 64), dict(__input_sha256__='bad'),
                       dict(__sample_id__=['fixture']), dict(y=1.), dict(x=np.ones((1, 2)))]:
            with self.subTest(change=change):
                np.savez(self.b, **{**self.dq, **change})
                with self.assertRaises(ValueError):
                    tool.run(self.a, self.b, self.out)
                self.assertFalse(self.out.exists())
        for key in self.dq:
            with self.subTest(missing=key):
                np.savez(self.b, **{k: v for k, v in self.dq.items() if k != key})
                with self.assertRaises(ValueError):
                    tool.compare(self.a, self.b)

    def test_invalid_numeric_input(self):
        for bad in [np.array([0, 1], np.int8), np.array([{}, None]), np.array([np.nan, 0.]),
                    np.array([1., np.inf]), np.array([]), np.array([True, False])]:
            with self.subTest(dtype=bad.dtype):
                np.savez(self.b, **dict(self.dq, x=bad))
                with self.assertRaises(ValueError):
                    tool.compare(self.a, self.b)

    def test_zero_and_exact_match(self):
        np.savez(self.a, **dict(self.ref, x=0., y=0., z=5., w=2.))
        np.savez(self.b, **dict(self.dq, w=2., z=0., y=1., x=0.))
        tensors = tool.run(self.a, self.b, self.out)['tensors']
        for k in ('x', 'y'):
            self.assertIsNone(tensors[k]['cosine'])
            self.assertIsNone(tensors[k]['sqnr_db'])
            self.assertEqual(tensors[k]['sqnr_reason'], 'ZERO_REFERENCE')
        self.assertEqual(tensors['z']['cosine_reason'], 'ZERO_CANDIDATE')
        self.assertEqual(tensors['z']['sqnr_db'], 0.)
        self.assertEqual(tensors['w']['sqnr_reason'], 'EXACT_MATCH')
        self.assertEqual(tensors['w']['cosine'], 1.)
        self.assertIsNone(tensors['w']['sqnr_db'])

    def test_float64_dynamic_range(self):
        for scale in (1e-200, 1e200):
            a = np.array([scale, -scale])
            m = tool.metrics('x', a, -a)
            self.assertAlmostEqual(m['cosine'], -1.)
            self.assertAlmostEqual(m['sqnr_db'], -20 * math.log10(2))


if __name__ == '__main__':
    unittest.main()
