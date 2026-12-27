"""Synthetic depth in metres. No device, network, archive, or CV dependency."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import j12_rgbd as tool


class DepthTests(unittest.TestCase):
    def test_center_roi_and_depth_units(self):
        depth = np.full((480, 640), 4500, np.uint16)
        depth[180:300, 240:400] = 1250
        depth[180, 240] = 5  # One extreme outlier must not become nearest distance.
        for units, expected in ((1000, 1.25), (5000, .25)):
            row = tool.Depth().step(depth, 0, scale=units)
            self.assertEqual(row['roi'], [240, 180, 400, 300])
            self.assertEqual((row['valid_count'], row['valid_ratio']), (19200, 1.))
            self.assertEqual((row['depth_m'], row['near_m']), (expected, expected))
            tool.verify(depth, row, units)
            json.dumps(row, allow_nan=False)

    def test_near_rank_and_masked_median(self):
        roi = (0, 0, 6, 2)
        values = np.array([[0, 300, 400, 500, 600, 700], [850, 900, 1000, 1100, 1200, 65535]], np.uint16)
        row = tool.Depth().step(values, 1, roi=roi)
        self.assertEqual((row['valid_count'], row['pixel_count']), (10, 12))
        self.assertEqual((row['near_m'], row['depth_m']), (.3, .775))
        values[0, 0] = 1
        row = tool.Depth().step(values, 2, roi=roi)
        self.assertEqual((row['near_m'], row['depth_m']), (.3, .7))  # ceil(11*0.10) = 2
        tool.verify(values, row, 1000)

    def test_sentinel_and_uint16_sum_overflow(self):
        region = np.array([[61000, 63000, 0, 65535]], np.uint16)
        row = tool.Depth().step(region, 0, roi=(0, 0, 4, 1), scale=10000)
        self.assertTrue(row['valid'])
        self.assertEqual((row['depth_m'], row['valid_ratio']), (6.2, .5))
        region[0, 1] = 0
        row = tool.Depth().step(region, 1, roi=(0, 0, 4, 1))
        self.assertFalse(row['valid'])
        self.assertEqual(row['reason'], 'LOW_COVERAGE')
        self.assertIsNone(row['depth_m'])
        self.assertIsNone(row['near_m'])
        for invalid in [0, 65535]:
            region.fill(invalid)
            self.assertEqual(tool.Depth().step(region, 0)['reason'], 'NO_DEPTH')

    def test_invalid_inputs(self):
        image = np.ones((16, 16), np.uint16)
        for bad in (None, image.astype(np.float32), image.astype(np.uint8), image[..., None], image[:0]):
            self.assertEqual(tool.Depth().step(bad, 0)['reason'], 'BAD_DEPTH')
        for scale in (False, 0, -1, float('inf'), float('nan'), .001):
            self.assertEqual(tool.Depth().step(image, 0, scale=scale)['reason'], 'BAD_SCALE')
        for roi in ((-1, 0, 3, 3), (0, 0, 17, 4), (1, 1, 1, 1), (1, 1, True, 2)):
            self.assertEqual(tool.Depth().step(image, 0, roi=roi)['reason'], 'BAD_ROI')

    def test_no_stale_reuse(self):
        model = tool.Depth()
        image = np.full((12, 12), 1000, np.uint16)
        self.assertTrue(model.step(image, 4)['valid'])
        self.assertIsNone(model.step(None, 5)['depth_m'])
        for old in (4, 5):
            self.assertEqual(model.step(image, old)['reason'], 'STALE_FRAME')
        self.assertTrue(model.step(image, 6)['valid'])

    def test_unique_association_and_strict_tolerance(self):
        self.assertEqual(tool.associate([100, 127, 50100], [120, 30100]), [(127, 120)])
        self.assertEqual(tool.associate([1000, 40000], [999, 59999]), [(1000, 999), (40000, 59999)])

    def test_unknown_archive_refused_before_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory)/'bad.zip'
            archive.write_bytes(b'bad')
            out = Path(directory)/'out'
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                tool.prepare(archive, out)
            self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
