"""Synthetic grayscale clips only. No device, model or Agent process."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import j09_motion as motion
from j13_flow import Tracker

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None


def detect(tracker, i, x):
    return tracker.step(i, [(0, 41, .95, x, 36, x+20, 56)])


class Geometry(unittest.TestCase):
    def test_prediction_is_not_a_detection(self):
        tracker = Tracker()
        t = detect(tracker, 0, 35)[0]
        first = motion._move(t, 6, 0, (96, 128))
        second = motion._move(first, 6, 0, (96, 128))
        for moved in (first, second):
            motion.sync(tracker, [moved])
            self.assertIsNone(moved['score'])
            self.assertFalse(moved['confirmed'])
            self.assertEqual((tracker.active[1]['end'], tracker.active[1]['hits']), (0, 1))
        self.assertEqual(t['box'], [35, 36, 55, 56])
        self.assertEqual(second['anchor_px'], [57, 56])
        self.assertEqual(detect(tracker, 3, 53)[0]['track_id'], 1)
        self.assertEqual(tracker.active[1]['hits'], 2)
        stale = Tracker()
        detect(stale, 0, 35)
        self.assertEqual(detect(stale, 3, 53)[0]['track_id'], 2)

    def test_bad_identity_does_not_partially_update(self):
        tracker = Tracker()
        t = detect(tracker, 0, 35)[0]
        moved = motion._move(t, 2, 1, (96, 128))
        for bad in (dict(t, track_id=2), dict(t, class_id=39), moved):
            with self.assertRaises(ValueError):
                motion.sync(tracker, [moved, bad])
            self.assertEqual(tracker.active[1]['box'], t['box'])

    def test_both_clipping_limits_and_bottom_anchor(self):
        t = dict(box=[88, 20, 128, 60], score=.9)
        clipped = motion._move(t, 2, 0, (96, 128))
        self.assertEqual(clipped['box'], [90, 20, 128, 60])
        self.assertEqual(clipped['anchor_px'], [109, 60])
        self.assertIsNone(motion._move(dict(box=[28, 20, 128, 60]), 2.01, 0, (96, 128)))
        self.assertIsNone(motion._move(dict(box=[0, 0, 20, 20]), -1, -1, (96, 128)))
        self.assertIsNone(motion._move(dict(box=[0, 0, 20, 20]), -1.1, 0, (96, 128)))


@unittest.skipUnless(cv2 is not None, 'OpenCV and NumPy required for image fixtures')
class Motion(unittest.TestCase):
    def setUp(self):
        self.blank = np.full((96, 128), 40, np.uint8)
        self.patch = np.random.default_rng(9).integers(20, 230, (20, 20), dtype=np.uint8)

    def image(self, x):
        out = self.blank.copy()
        out[36:56, x:x+20] = self.patch
        return out

    def test_fast_horizontal_translation(self):
        for method in (motion.transport, motion.template):
            with self.subTest(method=method.__name__):
                tracker = Tracker()
                tracks = detect(tracker, 0, 35)
                for x in (35, 41):
                    tracks, reason = method(cv2, np, self.image(x), self.image(x+6), tracks)
                    self.assertEqual(reason, 'track')
                    motion.sync(tracker, tracks)
                    self.assertAlmostEqual(tracks[0]['box'][0], x+6, delta=.5)
                self.assertEqual(detect(tracker, 3, 53)[0]['track_id'], 1)
                self.assertEqual(tracker.active[1]['hits'], 2)

    def test_local_template_rejects_texture_ambiguity_and_large_motion(self):
        tracks = detect(Tracker(), 0, 35)
        for old, new, reason in ((self.blank, self.blank, 'texture'),
                                 (self.image(35), self.image(48), 'motion'),
                                 (self.image(35), self.blank, 'match')):
            self.assertEqual(motion.template(cv2, np, old, new, tracks), (None, reason))
        old, new = self.blank.copy(), self.blank.copy()
        old[10:20, 40:50] = self.patch[:10, :10]
        for x in (34, 46):
            new[10:20, x:x+10] = self.patch[:10, :10]
        result = motion.template(cv2, np, old, new, [dict(box=[40, 10, 50, 20])])
        self.assertEqual(result, (None, 'ambiguous'))

    def test_lk_consistency_and_dynamic_border(self):
        cv = Mock(wraps=cv2)
        cv.error = cv2.error
        t = dict(box=[88, 20, 128, 60])
        p = np.array([[[x, y]] for x in (98, 108, 118) for y in (30, 40, 50)], np.float32)
        valid = np.ones((9, 1), np.uint8)
        err = np.zeros((9, 1), np.float32)
        for dx, backward, reason in [(2, 0, 'track'), (3, 0, 'border'),
                                     (1, 2, 'flow'), (13, 0, 'motion')]:
            cv.calcOpticalFlowPyrLK.side_effect = [
                (p + [dx, 0], valid, err), (p + [backward, 0], valid, err)]
            moved, actual = motion.transport(cv, np, self.blank, self.blank, [t])
            self.assertEqual(actual, reason)
            if moved:
                self.assertEqual(moved[0]['anchor_px'], [109, 60])
        self.assertEqual(motion.transport(cv2, np, self.blank, self.blank + 13, [t]), (None, 'scene'))


if __name__ == '__main__':
    unittest.main()
