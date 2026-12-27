"""Offline scheduler tests without a camera, model or board."""
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'agent'), str(ROOT/'tools')]
from edgevision_agent.diag_policy import plan
import j09_adaptive as sched

try:
    import numpy as np
except ImportError:
    np = None


class Adaptive(unittest.TestCase):
    def test_policy_and_forced_refresh(self):
        stable = [{'confirmed': True}]
        for tracks in ([], stable+[{'confirmed': False}]):
            self.assertEqual(sched.gate(plan, tracks, 0, False), 'unstable')
        self.assertEqual(sched.gate(plan, stable, 1, False), 'track')
        self.assertEqual(sched.gate(plan, stable, 2, False), 'periodic')
        self.assertEqual(sched.gate(plan, stable, 0, True), 'last')

    def test_same_class_one_to_one_and_skipped_subset(self):
        cup = (41, [0, 0, 3, 2])
        bottle = (39, [0, 0, 3, 2])
        other = (0, [0, 0, 3, 2])
        self.assertEqual(sched.match([cup], [bottle]), 0)
        self.assertEqual(sched.match([cup], [(41, [1, 0, 4, 2])]), 1)  # IoU = .5
        self.assertEqual(sched.match([cup], [(41, [2, 0, 5, 2])]), 0)
        report = sched.score({0: [cup], 1: [bottle, other]},
                             {0: ('unstable', [cup]), 1: ('track', [other, cup, other])})
        self.assertEqual(report['all']['matched'], 2)
        self.assertEqual(report['all']['matched_over_predicted'], .5)
        self.assertEqual(report['cup_bottle']['matched_over_reference'], .5)
        self.assertEqual(report['skipped_cup_bottle']['matched'], 0)
        self.assertEqual(report['skipped']['frames'], 1)
        with self.assertRaises(ValueError):
            sched.score({1: [cup]}, {})

    @unittest.skipIf(np is None, 'NumPy unavailable')
    def test_forward_backward_flow_and_fallbacks(self):
        cv = MagicMock()
        cv.error = RuntimeError
        cv.mean.return_value = (3.,)
        tracks = [dict(box=[10, 20, 30, 40], confirmed=True)]
        p = np.array([[[x, y]] for x in (15, 20, 25) for y in (25, 30, 35)], np.float32)
        ok = np.ones((9, 1), np.uint8)
        e = np.zeros((9, 1), np.float32)
        for motion, backward, status, expected in (
                (2, 0, ok, 'track'), (2, 3, ok, 'flow'), (2, 0, ok*0, 'flow'),
                (10, 0, ok, 'motion'), (-11, 0, ok, 'motion')):
            with self.subTest(expected=expected):
                cv.calcOpticalFlowPyrLK.side_effect = [(p+motion, status, e), (p+backward, ok, e)]
                result, reason = sched.transport(cv, np, None, None, tracks)
                self.assertEqual(reason, expected)
                if result:
                    self.assertEqual(result[0]['box'], [12, 22, 32, 42])
        cv.calcOpticalFlowPyrLK.side_effect = RuntimeError()
        self.assertEqual(sched.transport(cv, np, None, None, tracks), (None, 'flow'))
        cv.mean.return_value = (13.,)
        self.assertEqual(sched.transport(cv, np, None, None, tracks), (None, 'scene'))

    @unittest.skipIf(np is None, 'NumPy unavailable')
    def test_trial_resets_detector_and_falls_back_on_same_frame(self):
        cv, yolo, infer = MagicMock(), MagicMock(), MagicMock()
        caps = [MagicMock(), MagicMock()]
        for cap in caps:
            cap.get.return_value = 10
            cap.read.side_effect = [(True, MagicMock(shape=(192, 320, 3)))]*7 + [(False, None)]
        cv.VideoCapture.side_effect = caps
        yolo.letterbox.return_value = (np.zeros((3, 4, 4), np.uint8), {})
        yolo.decode.return_value = [[0, 41, .9, 10, 10, 30, 30]]
        events = iter(('track', 'track', 'flow', 'track', 'track'))

        def moved(cv, np, old, new, tracks):
            reason = next(events)
            return (tracks if reason == 'track' else None), reason

        with patch.dict(sys.modules, cv2=cv, yolo_reference=yolo), \
                patch.object(sched.time, 'monotonic', side_effect=[100, 101]), \
                patch.object(sched, 'transport', side_effect=moved) as lk:
            observations, stats = sched.trial({'a': ('a', 7), 'b': ('b', 7)}, infer, plan)
        self.assertEqual((stats['frames'], stats['skipped'], infer.call_count), (14, 4, 10))
        self.assertEqual([observations['a', i][0] for i in range(7)],
                         ['unstable']*3 + ['track']*2 + ['periodic', 'last'])
        self.assertEqual([observations['b', i][0] for i in range(7)],
                         ['unstable']*3 + ['flow', 'track', 'track', 'last'])
        self.assertEqual(observations['b', 3][1], [(41, [10, 10, 30, 30])])
        self.assertEqual(lk.call_count, 5)
        for cap in caps:
            cap.release.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()
