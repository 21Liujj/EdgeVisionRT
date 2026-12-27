"""Reproducible, camera-free checks of 2D motion cues."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
try:
    import cv2 as cv
    import numpy as np
except ImportError:
    cv = np = None
else:
    import j09_ego as ego


@unittest.skipUnless(cv is not None, 'OpenCV and NumPy required')
class MotionTests(unittest.TestCase):
    def setUp(self):
        self.image = ego._frame(ego._scene(41, 180), 0, False)[0]
        self.m = ego.Ego()

    def invalid(self, row):
        self.assertFalse(row['valid'])
        self.assertTrue(row['reason'])
        self.assertIsNone(row['dx'])
        self.assertIsNone(row['dy'])
        self.assertIsNone(row['rotation_deg'])
        self.assertEqual(row['moving_boxes'], [])
        self.assertEqual(json.loads(json.dumps(row, allow_nan=False)), row)

    def test_center_motion_rotation_and_exposed_border(self):
        self.invalid(self.m.step(self.image, 3))
        transform = cv.getRotationMatrix2D((159.5, 89.5), 3, 1)
        transform[:, 2] += (4, -3)
        current = cv.warpAffine(self.image, transform, (320, 180), borderValue=(255, 255, 255))
        row = self.m.step(current, 9)
        self.assertTrue(row['valid'])
        self.assertAlmostEqual(row['dx'], 4, delta=.45)
        self.assertAlmostEqual(row['dy'], -3, delta=.45)
        self.assertAlmostEqual(row['rotation_deg'], 3, delta=.25)
        self.assertGreaterEqual(row['inliers'], 12)
        self.assertEqual(row['moving_boxes'], [])

    def test_motion_proposals_serializable_and_bounded(self):
        scene = ego._scene(17, 192)
        self.m.step(ego._frame(scene, 0, True)[0], 0)
        image, _, _, box = ego._frame(scene, 1, True)
        row = self.m.step(image, 1)
        self.assertEqual(json.loads(json.dumps(row, allow_nan=False)), row)
        self.assertTrue(row['valid'])
        self.assertTrue(any(ego._iou(b, box) >= .5 for b in row['moving_boxes']))
        self.assertLessEqual(len(row['moving_boxes']), 6)
        for x, y, u, v in row['moving_boxes']:
            self.assertTrue(0 <= x < u <= 320 and 0 <= y < v <= 192)

    def test_gap_resolution_order_and_missing_input(self):
        self.m.step(self.image, 0)
        for frame_id in (7, 7, 4):
            row = self.m.step(self.image, frame_id)
            self.invalid(row)
            self.assertEqual(row['reason'], 'gap')
        self.assertTrue(self.m.step(self.image, 5)['valid'])
        taller = ego._frame(ego._scene(41, 192), 0, False)[0]
        self.assertEqual(self.m.step(taller, 6)['reason'], 'shape')
        self.invalid(self.m.step(None, 7))
        self.assertEqual(self.m.step(taller, 8)['reason'], 'first')
        self.m.reset()
        self.assertEqual(self.m.step(taller, 9)['reason'], 'first')

    def test_missing_texture_local_support_and_scene_cut(self):
        flat = np.zeros_like(self.image)
        local = flat.copy()
        local[50:90, 50:110] = self.image[50:90, 50:110]
        self.m.step(flat, 0)
        self.invalid(self.m.step(flat, 1))
        self.invalid(self.m.step(local, 2))
        self.invalid(self.m.step(local, 3))
        self.m.reset()
        self.m.step(self.image, 0)
        cut = ego._frame(ego._scene(4, 180), 0, False)[0]
        self.invalid(self.m.step(cut, 1))
        # Only the new scene can seed recovery. No bridging across the cut.
        self.assertTrue(self.m.step(cut, 2)['valid'])
        self.invalid(self.m.step(np.roll(cut, (50, 60), axis=(0, 1)), 3))

    def test_fixed_pair_comparison(self):
        report = ego.evaluate(frames=25, seed=42, height=192)
        self.assertEqual(report['pairs_per_clip'], 24)
        self.assertEqual(sum(report['reasons'].values()), 48)
        self.assertGreaterEqual(report['valid_pairs'], 46)
        self.assertLess(report['center_error_px_p95'], .6)
        base, aligned = report['uncompensated'], report['compensated']
        self.assertLess(aligned['false_positive_frames'], base['false_positive_frames'])
        self.assertGreater(aligned['foreground_hits'], base['foreground_hits'])
        self.assertGreaterEqual(aligned['foreground_hits'], 20)
        self.assertGreater(report['step_ms_p95'], 0)


if __name__ == '__main__':
    unittest.main()
