"""Differential checks for the single-label fast path. Set J09_CANDIDATES_LIB for a built library."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
try:
    import numpy as np
    from j09_candidates import load
    from yolo_reference import decode
except ImportError as exc:
    raise unittest.SkipTest('NumPy and OpenCV required') from exc


class Candidates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        library = os.environ.get('J09_CANDIDATES_LIB')
        if not library:
            compiler = shutil.which('g++') or shutil.which('clang++')
            if not compiler:
                raise unittest.SkipTest('Set J09_CANDIDATES_LIB or install a C++17 compiler')
            tmp = tempfile.TemporaryDirectory()
            cls.addClassCleanup(tmp.cleanup)
            library = Path(tmp.name) / ('j09.dll' if os.name == 'nt' else 'libj09.so')
            subprocess.run([compiler, '-std=c++17', '-O3', '-fPIC', '-shared', '-Iinclude',
                            'src/j09_candidates.cc', '-o', str(library)], check=True, cwd=ROOT)
            if os.name == 'nt':
                # A loaded DLL cannot be deleted when the fixture directory closes.
                cls.addClassCleanup(cls.unload_temporary_dll, str(library))
        cls.fast = staticmethod(load(Path(library)))

    @staticmethod
    def unload_temporary_dll(path):
        import ctypes as ct
        kernel = ct.WinDLL('kernel32')
        kernel.GetModuleHandleW.restype = ct.c_void_p
        handle = kernel.GetModuleHandleW(ct.c_wchar_p(path))
        if handle:
            kernel.FreeLibrary(ct.c_void_p(handle))

    def setUp(self):
        self.geom = dict(width=320, height=192, left=0, top=128, scale=2.)
        self.x = np.zeros((84, 8400), np.float32)

    def compare(self, x, confidence=.25):
        expected = decode(x, self.geom, confidence)
        self.assertEqual(self.fast(x, self.geom, confidence), expected)
        return expected

    def test_threshold_ties_anchor_order_and_nms(self):
        self.assertEqual(self.compare(self.x), [])
        self.x[:4] = np.array([200, 250, 40, 30], np.float32)[:, None]
        self.x[4, 0] = .25
        self.x[8, 1199] = self.x[9, 1199] = .75
        self.x[8, 1200] = .75  # Same class and geometry, higher anchor loses.
        self.x[4, 1201] = .75  # Other class survives.
        self.x[83, 8399] = np.nextafter(np.float32(.25), np.float32(1))
        boxes = self.compare(self.x[None])
        self.assertEqual([b[:2] for b in boxes], [[1199, 4], [1201, 0], [8399, 79]])
        self.assertEqual(boxes[0][3:], [90., 53.5, 110., 68.5])
        self.assertEqual(self.compare(self.x, .75), [])
        # The original COCO multi-label branch must still keep the other tied class.
        multi = decode(self.x, self.geom, .25, multi_label=True)
        self.assertEqual([b[:2] for b in multi], [[1199, 4], [1199, 5], [1201, 0], [8399, 79]])

    def test_seeded_sparse_differential_and_strides(self):
        rng = np.random.default_rng(91)
        for confidence in (0.001, .25, .65):
            x = rng.random(self.x.shape, dtype=np.float32) * np.float32(confidence)
            x[:2] = rng.uniform(-60, 700, (2, 8400))
            x[2:4] = rng.uniform(0, 500, (2, 8400))
            x[rng.integers(4, 84, 120), rng.integers(0, 8400, 120)] = rng.uniform(confidence, 1, 120)
            for raw in (x[None], x[:, ::-1], np.asfortranarray(x), x.astype(np.float64)):
                with self.subTest(confidence=confidence, strides=raw.strides):
                    self.compare(raw, confidence)

    def test_dense_output_cap_and_zero_size(self):
        self.x[:2] = -5.
        self.x[2:4] = -0.
        self.x[-1] = 1
        boxes = self.compare(self.x)
        self.assertEqual(len(boxes), 300)
        self.assertEqual(boxes[-1][:2], [299, 79])
        self.assertEqual(self.compare(self.x, 1), [])

    def test_bad_values_even_on_suppressed_anchors(self):
        for row, bad in [(0, np.nan), (1, np.inf), (2, -1), (3, -.01), (2, np.inf),
                         (4, np.nan), (5, -np.inf), (39, np.inf), (82, -.01), (83, 1.001)]:
            self.x[row, -1] = bad
            for fn in (decode, self.fast):
                with self.subTest(row=row, bad=bad, fn=fn.__name__), \
                        self.assertRaisesRegex(ValueError, 'INVALID_MODEL_OUTPUT'):
                    fn(self.x, self.geom, confidence=1)
            self.x[row, -1] = 0
        with self.assertRaises(ValueError):
            self.fast(self.x[:, :-1], self.geom)


if __name__ == '__main__':
    unittest.main()
