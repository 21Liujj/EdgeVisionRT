"""J04 decode conventions and ID association on constructed inputs (no model weights)."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'perception'))
try:
    import numpy as np
    from edgevision_perception import rtmdet_ins as ins
    from edgevision_perception.tracking import Tracker, contact_anchor
    from edgevision_perception.tracking_reid import RecoveringTracker, TrackConfig
except ImportError as error:
    print(f'SKIP: {error}')
    raise SystemExit(77)


def det(x, class_id=39, score=0.9):
    return {'box': [x, 100, x + 40, 200], 'class_id': class_id, 'score': score}


class DecodeTest(unittest.TestCase):
    def outputs(self):
        out = {}
        for s in ins.STRIDES:
            n = 640 // s
            out[f'cls{s}'] = np.full((1, 80, n, n), -20.0, np.float32)
            out[f'reg{s}'] = np.zeros((1, 4, n, n), np.float32)
            out[f'kernel{s}'] = np.zeros((1, 169, n, n), np.float32)
        out['mask_feat'] = np.zeros((1, 8, 80, 80), np.float32)
        out['cls16'][0, 41, 5, 7] = 4.0
        out['reg16'][0, :, 5, 7] = [10, 20, 30, 40]
        out['kernel16'][0, -1, 5, 7] = 5.0  # last bias only: probability high everywhere
        return out

    def test_box_from_point_distances_and_mask_in_source_frame(self):
        outputs = self.outputs()
        _, meta = ins.preprocess(np.zeros((360, 640, 3), np.uint8))
        found = ins.decode_boxes(outputs)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]['class_id'], 41)
        np.testing.assert_allclose(found[0]['box'], [102, 60, 142, 120])
        mask = ins.decode_masks(outputs['mask_feat'], found, meta)[0]
        self.assertEqual(mask.shape, (360, 640))
        self.assertTrue(mask.all())
        np.testing.assert_allclose(ins.to_source_box(np.array([10.0, 20, 700, 700]), meta), [10, 20, 640, 360])


class TrackerTest(unittest.TestCase):
    def ids(self, states):
        return sorted(s['track_id'] for s in states if s['visible'])

    def test_short_occlusion_keeps_id_and_long_occlusion_does_not(self):
        tracker = Tracker(max_occlusion_s=0.5)
        self.assertEqual(self.ids(tracker.update(0.0, [det(100), det(300)])), [1, 2])
        states = tracker.update(0.1, [det(102)])
        self.assertEqual([(s['track_id'], s['visible']) for s in states], [(1, True), (2, False)])
        self.assertEqual(self.ids(tracker.update(0.2, [det(104), det(301)])), [1, 2])
        tracker.update(0.3, [det(104)])
        self.assertEqual(self.ids(tracker.update(1.5, [det(104), det(301)])), [3, 4])

    def test_ambiguous_reassociation_is_flagged_not_guessed(self):
        tracker = Tracker()
        tracker.update(0.0, [det(100), det(140)])
        tracker.update(0.1, [])
        states = tracker.update(0.2, [det(120)])
        self.assertTrue(all(s['conflicted'] for s in states if s['track_id'] in (1, 2)))
        self.assertEqual(self.ids(states), [3])
        for n in range(3, 20):  # no cascade of new identities after one conflict
            states = tracker.update(n / 10, [det(120)])
            self.assertEqual(self.ids(states), [3])
            self.assertEqual(len(states), 1)

    def test_duplicate_detection_does_not_open_a_second_track(self):
        tracker = Tracker()
        tracker.update(0.0, [det(100)])
        states = tracker.update(0.1, [det(100), det(104, score=0.5)])
        self.assertEqual([s['track_id'] for s in states], [1])

    def test_low_score_and_late_frames(self):
        tracker = Tracker()
        self.assertEqual(tracker.update(1.0, [det(100, score=0.1)]), [])
        with self.assertRaisesRegex(ValueError, 'LATE'):
            tracker.update(1.0, [det(100)])

    def test_anchor_is_the_lowest_visible_part(self):
        mask = np.zeros((100, 100), bool)
        mask[10:80, 20:40] = True
        mask[80:90, 50:54] = True
        self.assertEqual(contact_anchor(mask), [51.5, 89.0])
        self.assertEqual(contact_anchor(box=[0, 0, 10, 20]), [5, 20])


class RecoveringTrackerTest(unittest.TestCase):
    def looks(self, k):
        hist = np.zeros(128, np.float32)
        hist[k] = 1.0
        return hist

    def det(self, x, k):
        return {**det(x), 'appearance': self.looks(k)}

    def run_frames(self, tracker, start, count, dets):
        for n in range(count):
            states = tracker.update(start + n / 30, dets)
        return states

    def test_reidentifies_after_long_gap_by_appearance(self):
        tracker = RecoveringTracker(TrackConfig(mask_cost=False))
        first = self.run_frames(tracker, 0.0, 10, [self.det(100, 3), self.det(300, 9)])
        ids = {s['box'][0] < 200: s['track_id'] for s in first}
        self.run_frames(tracker, 0.5, 40, [self.det(300, 9)])
        states = self.run_frames(tracker, 2.0, 1, [self.det(120, 3), self.det(300, 9)])
        self.assertEqual({s['box'][0] < 200: s['track_id'] for s in states if s['visible']}, ids)

    def test_two_lookalikes_give_unknown_not_a_guess(self):
        tracker = RecoveringTracker(TrackConfig(mask_cost=False))
        self.run_frames(tracker, 0.0, 10, [self.det(100, 5), self.det(200, 5)])
        self.run_frames(tracker, 0.5, 40, [])
        states = self.run_frames(tracker, 2.0, 1, [self.det(150, 5)])
        shown = [s for s in states if s['visible']]
        self.assertEqual([(s['track_id'], s['identity']) for s in shown], [(3, 'unknown')])

    def test_appearance_gate_refuses_a_swapped_look(self):
        gated = RecoveringTracker(TrackConfig(mask_cost=False, appearance_gate=0.5))
        plain = RecoveringTracker(TrackConfig(mask_cost=False))
        for tracker in (gated, plain):
            self.run_frames(tracker, 0.0, 10, [self.det(100, 1), self.det(300, 2)])
        swapped = [self.det(100, 2), self.det(300, 1)]
        by_x = lambda states: {s['box'][0] < 200: s['track_id'] for s in states if s['visible']}
        self.assertEqual(by_x(plain.update(0.5, swapped)), {True: 1, False: 2})
        self.assertEqual(by_x(gated.update(0.5, swapped)), {True: 2, False: 1})


if __name__ == '__main__':
    unittest.main()
