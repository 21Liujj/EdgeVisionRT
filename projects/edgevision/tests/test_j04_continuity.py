"""Exercise blind continuity without Jetson, videos, labels, or model files."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import j04_continuity as c
from j04_bottle import propose

A = [39, .2, 0, 0, 13, 8]
B = [39, .2, 7, 0, 20, 8]  # IoU(A,B) = .30 exactly
C = [39, .2, 30, 0, 43, 8]


def clip(frames):
    prev, rows = [], []
    for boxes in frames:
        strong, extra, prev = propose(boxes, prev, [])
        rows.append(dict(strong=strong, extra=extra))
    return c.per_clip(rows)


class ContinuityTest(unittest.TestCase):
    def test_adjacent_jump_not_missing(self):
        m = c.describe([0]*3, [A, B, C])
        self.assertEqual((m['added'], m['runs'], m['longest_run']), (3, 1, 3))
        self.assertEqual((m['adjacent_jumps'], m['inner_breaks'], m['ends_added']), (1, 0, 1))

    def test_end_reasons_and_gaps(self):
        m = c.describe([0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0],
                       [None, A, None, None, B, None, None, C, C, C, C])
        self.assertEqual((m['to_strong'], m['to_empty'], m['ends_added']), (1, 1, 1))
        self.assertEqual((m['runs'], m['singletons'], m['available']), (3, 2, 7))
        self.assertEqual((m['inner_breaks'], m['longest_inner'], m['longest_empty']), (2, 2, 2))

    def test_leading_trailing_and_absent(self):
        for seq in ([None, None, A, None], [A, None, None], [None, None]):
            m = c.describe([0]*len(seq), seq)
            self.assertEqual((m['longest_empty'], m['longest_inner'], m['inner_breaks']), (2, 0, 0))

    def test_clip_boundary_and_repeat(self):
        a = clip([[A], [B]])
        b = clip([[A]])
        m = c.aggregate([a, b])
        w = m['variants']['weak10']
        self.assertEqual((w['runs'], w['ends_added'], w['longest_run']), (2, 2, 2))
        self.assertEqual(m['variants']['repeat10']['added'], 1)
        self.assertEqual(m['variants']['base']['longest_empty'], 2)

    def test_multiple_strong_boxes_one_frame(self):
        strong = [39, .35, 7, 0, 20, 8]
        cup = [41, .85, 7, 0, 20, 8]
        a = clip([[A, cup], [A, strong, strong], [cup]])
        m = c.aggregate([a])
        self.assertEqual((m['strong_boxes'], m['strong_frames']), (2, 1))
        self.assertEqual(m['variants']['weak20']['to_strong'], 1)
        self.assertEqual(m['variants']['weak10']['added'], 1)

    def test_bad_inputs(self):
        for strong, extras in (([], []), ([0], []), ([2], [A])):
            self.assertRaises(ValueError, c.describe, strong, extras)
        good = clip([[A], [A]])
        for key, value in [('adjacent_jumps', 2), ('runs', 0), ('longest_empty', 1),
                           ('available', -1), ('ends_added', 0), ('added', True)]:
            bad = deepcopy(good)
            bad['variants']['weak10'][key] = value
            self.assertRaises(ValueError, c.aggregate, [bad])

    def test_impossible_spans(self):
        for frames, changes in [
                ([[A], [A], [A]], dict(longest_run=2)),
                ([[A], [], [A]], dict(longest_run=2)),
                ([[A], [], [A]], dict(to_empty=0, to_strong=1)),
                ([[A], [], [A]], dict(inner_breaks=2)),
                ([[], [], []], dict(longest_empty=1)),
                ([[], [], [A]], dict(longest_empty=1))]:
            bad = clip(frames)
            bad['variants']['weak10'].update(changes)
            self.assertRaises(ValueError, c.aggregate, [bad])
        bad = clip([[A]])
        bad['strong_boxes'] = 1
        self.assertRaises(ValueError, c.aggregate, [bad])

    def test_all_short_spans(self):
        # Check every short sequence of absent, strong-only and extra-only frames.
        for n in range(1, 7):
            for states in product(range(3), repeat=n):
                strong = [s == 1 for s in states]
                extras = [A if s == 2 else None for s in states]
                c.check_spans(c.describe(strong, extras), n, sum(strong))

    def test_frozen_totals_and_tamper(self):
        # Synthetic counts only. No episode identities or detector measurements.
        rows = []
        for i in range(3069):
            def proposal(lo, hi):
                return A if lo <= i < hi else None
            extra = dict(base=None, weak10=proposal(575, 1935), weak20=proposal(575, 1047),
                         repeat10=proposal(731, 1935), center10=proposal(732, 2533),
                         union10=proposal(575, 2533))
            rows.append(dict(strong=[[39, .4, 0, 0, 13, 8]] if i < 575 else [], extra=extra))
        clips = [c.per_clip(rows[i:i+220]) for i in range(0, len(rows), 220)]
        report = dict(source=c.PIN.copy(), note=c.NOTE, clips=clips, summary=c.aggregate(clips))
        c.verify(report)
        bad = deepcopy(report)
        bad['source']['rtm'] = 'a'*64
        self.assertRaises(ValueError, c.verify, bad)
        bad = deepcopy(report)
        bad['summary']['variants']['base']['added'] = False
        self.assertRaises(ValueError, c.verify, bad)
        report['summary']['variants']['weak20']['runs'] += 1
        self.assertRaises(ValueError, c.verify, report)


if __name__ == '__main__':
    unittest.main()
