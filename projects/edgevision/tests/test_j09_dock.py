"""Offline ArUco detection tests, no physical dock, camera or calibration."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import j09_dock as tool


class Metrics(unittest.TestCase):
    def test_nearest_rank_and_empty(self):
        self.assertIsNone(tool.summary([])['p95'])
        self.assertEqual(tool.summary(range(1, 21)), dict(n=20, p50=10, p95=19, maximum=20))
        with self.assertRaises(ValueError):
            tool.replay(0)


@unittest.skipUnless(hasattr(tool.cv, 'aruco'), 'Requires OpenCV ArUco')
class DockTest(unittest.TestCase):
    def setUp(self):
        self.dock = tool.Dock()
        self.cases = {k: (frame, truth) for k, frame, truth in tool.scenes(self.dock.dictionary, 0)}

    def test_valid_rotation_and_clutter(self):
        for i, name in enumerate(('translated', 'perspective', 'clutter')):
            frame, (code, center) = self.cases[name]
            result = self.dock.step(frame, i)
            self.assertTrue(result['valid'], name)
            self.assertEqual(result['ids'], [code])
            self.assertLess(tool.np.linalg.norm(center-result['centers'][0]), 1.5)
            json.dumps(result, allow_nan=False)
        rotated = tool.cv.rotate(self.cases['translated'][0], tool.cv.ROTATE_90_CLOCKWISE)
        self.assertEqual(self.dock.step(rotated, 3)['ids'], [7])

    def test_no_stale_or_low_quality_centers(self):
        self.assertTrue(self.dock.step(self.cases['translated'][0], 9)['valid'])
        for i, name in enumerate(('empty', 'noise', 'unlisted', 'small', 'faint', 'blurred',
                                  'duplicate', 'ambiguous'), 10):
            with self.subTest(name=name):
                result = self.dock.step(self.cases[name][0], i)
                self.assertFalse(result['valid'])
                self.assertEqual(result['ids'], [])
                self.assertEqual(result['centers'], [])
        self.assertEqual(self.dock.step(self.cases['translated'][0], 17)['reason'], 'STALE_FRAME')
        self.assertEqual(self.dock.step(None, 18)['reason'], 'BAD_FRAME')
        with self.assertRaises(ValueError):
            self.dock.step(None, True)

    def test_repeated_detection_and_separate_duplicate(self):
        frame = self.cases['translated'][0]
        corners, codes, _ = self.dock.detect(tool.cv.cvtColor(frame, tool.cv.COLOR_BGR2GRAY))
        twice = tool.np.repeat(codes, 2, axis=0)
        self.dock.detect = lambda gray: ([corners[0], corners[0].copy()], twice, [])
        self.assertEqual(self.dock.step(frame, 0)['ids'], [7])
        self.dock.detect = lambda gray: ([corners[0], corners[0]+75], twice, [])
        self.assertEqual(self.dock.step(frame, 1)['reason'], 'DUPLICATE_ID')

    def test_allow_list(self):
        for values in ((), (True,), (50,), (-1,)):
            with self.assertRaises(ValueError):
                tool.Dock(values)
        alt = tool.Dock((12,))
        self.assertEqual(alt.step(self.cases['unlisted'][0], 0)['ids'], [12])
        self.assertFalse(alt.step(self.cases['translated'][0], 1)['valid'])

    def test_replay_counts(self):
        report = tool.replay(3)
        self.assertEqual(report['frames'], 33)
        self.assertEqual((report['positive_frames'], report['correct_ids']), (9, 9))
        self.assertEqual((report['negative_frames'], report['false_positives']), (24, 0))
        self.assertEqual(report['step_ms']['n'], 33)
        self.assertLess(report['center_error_px']['p95'], 1.5)
        self.assertEqual(report['cases']['empty']['false_positive'], 0)


if __name__ == '__main__':
    unittest.main()
