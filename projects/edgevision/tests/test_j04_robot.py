"""J04 box diagnostics on constructed inputs, without model files or hardware."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import j04_robot_probe as probe
import j04_robot_score as score

BOX = [10., 20., 30., 40.]


def evaluate(boxes, pre=(), kind='yolo'):
    return score.describe(dict(boxes=boxes, pre=pre), BOX, 39, kind)


class Diagnostics(unittest.TestCase):
    def test_thresholds(self):
        row = evaluate([[39, .25, *BOX]])
        self.assertEqual(row['reason'], 'below_threshold')
        self.assertFalse(row['hit'])
        self.assertTrue(evaluate([[39, .30, *BOX]], kind='rtm')['hit'])
        self.assertFalse(evaluate([[39, .29, *BOX]], kind='rtm')['hit'])

    def test_raw_reasons(self):
        for cls, expected in [(41, 'not_top1'), (39, 'suppressed')]:
            r = evaluate([], [[cls, .4, .6 if cls == 41 else .2, 0., *BOX]])
            self.assertEqual(r['reason'], expected)
            self.assertTrue(r['raw_low'])

    def test_unmatched_and_nontarget(self):
        r = evaluate([[41, .9, *BOX]])
        self.assertTrue(r['agnostic'])
        self.assertEqual(r['reason'], 'other_class')
        self.assertEqual(evaluate([])['reason'], 'remaining')
        self.assertEqual(evaluate([[39, .9, 10., 20., 19., 40.]])['reason'], 'near_box')
        self.assertTrue(evaluate([[39, .9, 10., 20., 20., 40.]])['hit'])

    def test_aggregation(self):
        self.assertEqual(score.compare([True, False, True, False], [True, True, False, False]),
                         dict(both=1, first_only=1, second_only=1, neither=1))

    def test_yolo_reference_and_candidates(self):
        _, meta = probe.prepare('yolo', np.zeros((180, 320, 3), np.uint8))
        x = np.zeros((84, 8400), np.float32)
        x[:4, :3] = [[40], [200], [40], [40]]
        x[43, :3] = [.8, .7, .1]
        x[45, 2] = .15
        r = probe.result('yolo', x, meta)
        self.assertEqual(len(r['pre']), 3)
        self.assertEqual(r['pre'][2][0], 41)
        self.assertEqual(r['pre'][0][4:], BOX)
        self.assertEqual([d for d in r['boxes'] if d[1] > .25],
                         [d[1:] for d in probe.yolo.decode(x, meta)])

    def test_tiles_coordinates(self):
        def infer(x):
            self.assertEqual(x.shape, (1, 3, 640, 640))
            y = np.zeros((84, 8400), np.float32)
            y[:4, 0] = [320, 320, 128, 128]
            y[43, 0] = .9
            return y
        r = probe.tiled(np.zeros((180, 320, 3), np.uint8), infer)
        np.testing.assert_allclose([b[2:] for b in r['boxes']], [[72, 72, 108, 108], [212, 72, 248, 108]])

    def test_rtm_bgr_top_left(self):
        src = np.zeros((180, 320, 3), np.uint8)
        src[:, :, 0] = 255
        x, meta = probe.prepare('rtm', src)
        self.assertTrue(x.flags.c_contiguous)
        self.assertGreater(x[0, 0, 0, 0], 2.)
        self.assertLess(x[0, 2, 0, 0], -2.)
        self.assertAlmostEqual(float(x[0, 0, 360, 0]), (114-103.53)/57.375, places=5)
        np.testing.assert_allclose(probe.rtm.to_source_box(np.array([20, 40, 60, 80]), meta), BOX)


if __name__ == '__main__':
    unittest.main()
