"""No model, Jetson or camera needed."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from j09_board import Board, Scheduler, PROFILES, now
from j12_map import Pair
from j12_mono import Relative, prepare
from j12_order import score, clock_stats


class TestRelative(unittest.TestCase):
    def setUp(self):
        self.bgr = np.zeros((48, 64, 3), np.uint8)
        self.bgr[:, :, 2] = 255
        self.mono = Relative(lambda x: np.arange(65536, dtype=np.float32).reshape(1, 256, 256))

    def test_channels(self):
        x = prepare(self.bgr)
        self.assertEqual((x.dtype, x.shape, x.flags.c_contiguous), (np.float32, (1, 3, 256, 256), True))
        np.testing.assert_allclose(x[0, :, 16, 18], [1, 0, 0], atol=1e-6)
        self.assertRaises(ValueError, prepare, self.bgr.astype(float))

    def test_no_metric_field(self):
        r = self.mono.step(self.bgr, 0)
        self.assertEqual(r['relative_inv'].shape, self.bgr.shape[:2])
        self.assertFalse(r['relative_inv'].flags.writeable)
        self.assertFalse(any(k.endswith('_m') for k in r))
        for val in (np.nan, 1, np.inf):
            row = Relative(lambda _: np.full((1, 256, 256), val, np.float32)).step(self.bgr, 1)
            self.assertFalse(row['valid'])
            self.assertIsNone(row['relative_inv'])

    def test_sensor_precedence(self):
        b = Board('object_depth', lambda _: [], mono=self.mono, relative_period=1)
        p = Scheduler(b.periods, 'burst', 30, dict.fromkeys(b.periods, 1))
        for i, registered in enumerate((True, False)):
            pair = Pair(np.ones((48, 64), np.uint16), i, 1000, registered, i, i)
            out, _ = b.step(p, self.bgr, i, now(), pair)
            self.assertEqual(out['depth']['valid'], registered)
            self.assertFalse(out['relative']['valid'])
        out, _ = b.step(p, self.bgr, 2, now())
        self.assertEqual(out['depth']['reason'], 'NO_SENSOR')
        self.assertTrue(out['relative']['valid'])
        self.assertNotIn('relative', PROFILES['object_depth'])

    def test_period(self):
        b = Board('object_depth', lambda _: [], mono=self.mono)
        p = Scheduler(b.periods, 'burst', 30, dict.fromkeys(b.periods, 1))
        frames = []
        for i in range(12):
            out, _ = b.step(p, self.bgr, i, now())
            if 'relative' in out:
                frames.append(out['relative']['frame_id'])
        self.assertEqual(frames, [0, 6])
        self.assertRaises(ValueError, Board, 'object_depth', mono=self.mono, relative_period=0)

    def test_order(self):
        z = np.zeros((480, 640), np.uint16)
        z[20, 20:220:40] = [1000, 1100, 1199, 65535, 0]
        self.assertEqual(score(z, 1000, -z.astype(float)), dict(pairs=2, correct=2, ties=0))
        self.assertEqual(score(z, 1000, z.astype(float))['correct'], 0)
        self.assertEqual(score(z, 1000, np.zeros_like(z))['ties'], 2)

    def test_equal_deadlines_only(self):
        periods = dict(detect=1, depth=1, ego=2, pose=6, relative=6, segment=12)
        costs = {t:(5000000 if t == 'pose' else 1000000) for t in periods}
        for policy, fourth in [('spread', 'pose'), ('depth_first', 'relative')]:
            s = Scheduler(periods, policy, 30, costs)
            s.issue(0)
            order = [s.take(0)[0] for _ in range(6)]
            self.assertEqual(order[:4], ['detect', 'depth', 'ego', fourth])
            self.assertEqual(order[-1], 'segment')
        self.assertRaises(ValueError, Scheduler, dict(depth=1), 'depth_first', 30, dict(depth=1))

    def test_no_invented_headroom(self):
        s = Scheduler(dict(relative=6, pose=6), 'depth_first', 30,
                      dict(relative=9000000, pose=3000000))
        s.issue(0)
        self.assertEqual(s.take(28000000)[0], 'pose')
        self.assertIsNone(s.take(31000000))
        s.issue(1)
        self.assertEqual(s.take(s.tick(1))[:2], ('relative', 0))

    def test_trace(self):
        jobs = [['detect', 0, 0, 1000, 2000, 33333333, 1],
                ['depth', 0, 0, 3000, 5000, 33333333, 0],
                ['relative', 0, 0, 6000, 40000000, 33333333, 1]]
        self.assertEqual(clock_stats(jobs, 1, 1)['relative']['on_time'], 0)
        for bad in (jobs[:-1], jobs+jobs, jobs[::-1]):
            self.assertRaises(ValueError, clock_stats, bad, 1, 1)


if __name__ == '__main__':
    unittest.main()
