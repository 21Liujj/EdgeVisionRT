"""Byte-level M3 preprocessing differential. Set J09_PACK_LIB for a built library."""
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
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None


@unittest.skipIf(cv2 is None, 'OpenCV and NumPy required')
class Pack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from j09_pack import load
        library = os.environ.get('J09_PACK_LIB')
        if not library:
            compiler = shutil.which('g++') or shutil.which('clang++')
            if not compiler:
                raise unittest.SkipTest('Set J09_PACK_LIB or install a C++17 compiler')
            tmp = tempfile.TemporaryDirectory()
            cls.addClassCleanup(tmp.cleanup)
            library = Path(tmp.name) / ('j09_pack.dll' if os.name == 'nt' else 'libj09_pack.so')
            subprocess.run([compiler, '-std=c++17', '-O3', '-fPIC', '-shared', '-Iinclude',
                            'src/j09_pack.cc', '-o', str(library)], check=True, cwd=ROOT)
            if os.name == 'nt':
                cls.addClassCleanup(cls.unload_temporary_dll, str(library))
        cls.pack = staticmethod(load(Path(library)))

    @staticmethod
    def unload_temporary_dll(path):
        import ctypes as ct
        kernel = ct.WinDLL('kernel32')
        kernel.GetModuleHandleW.restype = ct.c_void_p
        handle = kernel.GetModuleHandleW(ct.c_wchar_p(path))
        if handle:
            kernel.FreeLibrary(ct.c_void_p(handle))

    def compare(self, bgr):
        from yolo_reference import letterbox
        chw, geom = letterbox(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        expected = chw[None].astype(np.float32) / np.float32(255)
        actual, meta = self.pack(bgr)
        self.assertEqual(meta, geom)
        self.assertEqual(actual.shape, (1, 3, 640, 640))
        self.assertEqual(actual.dtype, np.float32)
        self.assertTrue(actual.flags.c_contiguous)
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        return actual

    def test_all_bytes_channel_order_and_odd_padding(self):
        # No resize, all byte values per channel. Width 257 also exercises the SIMD tail.
        ramp = np.arange(640 * 257 * 3, dtype=np.uint8).reshape(640, 257, 3)
        x = self.compare(ramp)
        self.assertEqual(x[0, 0, 0, 191], np.float32(2) / np.float32(255))
        self.assertEqual(x[0, 2, 0, 191], 0)
        self.assertEqual(x[0, 0, 0, 190], np.float32(114) / np.float32(255))
        self.compare(ramp.transpose(1, 0, 2))

    def test_resize_up_down_odd_and_strided(self):
        rng = np.random.default_rng(37)
        for h, w in [(192, 320), (360, 640), (479, 641), (641, 479),
                     (1080, 1920), (1, 1), (1, 640), (640, 1), (640, 640)]:
            with self.subTest(height=h, width=w):
                self.compare(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
        source = rng.integers(0, 256, (361, 701, 3), dtype=np.uint8)
        self.compare(source[2:-1, 10:-8])
        self.compare(source[::-2, ::-2])

    def test_outputs_are_independent(self):
        original = np.full((192, 320, 3), [13, 77, 240], np.uint8)
        first, _ = self.pack(original)
        saved = first.tobytes()
        original.fill(0)
        second, _ = self.pack(original)
        self.assertFalse(np.shares_memory(first, second))
        self.assertTrue(first.tobytes() == saved)
        self.assertFalse(np.array_equal(first, second))

    def test_reject_invalid_images(self):
        for image in (None, np.empty((2, 3), np.uint8), np.empty((4, 5, 4), np.uint8),
                      np.empty((0, 2, 3), np.uint8), np.empty((5, 6, 3), np.float32),
                      np.empty((1, 2000, 3), np.uint8)):
            with self.assertRaises(ValueError):
                self.pack(image)


if __name__ == '__main__':
    unittest.main()
