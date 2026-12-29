"""Synthetic checks for optional hypotheses. No GPU or ground truth files."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import j04_bottle as bottle
from j04_center import top_bottle

WEAK = [39, .18, 12, 40, 20, 52]
STRONG = [39, .30, 12, 40, 20, 52]
CROP = [39, .19, 75, 50, 87, 74]


class BottleTest(unittest.TestCase):
    def test_no_double_add(self):
        strong, extra, _ = bottle.propose([WEAK, STRONG], [WEAK], [CROP])
        self.assertEqual(strong, [STRONG])
        self.assertFalse(any(extra.values()))

    def test_threshold_and_repeat(self):
        cup = [41, .9, 20, 40, 50, 52]
        strong, v, prev = bottle.propose([cup, WEAK], [], [CROP])
        self.assertEqual(strong, [cup])
        self.assertIsNone(v['base'])
        self.assertIsNone(v['repeat10'])
        self.assertIsNone(v['weak20'])
        self.assertEqual(v['weak10'], WEAK)
        self.assertEqual(v['union10'], WEAK)
        self.assertEqual(v['center10'], CROP)
        self.assertEqual(bottle.propose([WEAK], prev, [])[1]['repeat10'], WEAK)
        self.assertIsNone(bottle.propose([WEAK], [CROP], [])[1]['repeat10'])

    def test_short_side_and_rank(self):
        self.assertFalse(bottle.small([39, .15, 0, 0, 16, 16]))
        self.assertFalse(bottle.small([39, .099, 0, 0, 8, 16]))
        best = [39, .20, 1, 1, 12, 24]
        self.assertEqual(bottle.propose([WEAK, best], [], [])[1]['weak20'], best)
        self.assertEqual(bottle.propose([], [], [CROP])[1]['union10'], CROP)

    def test_crop_offset(self):
        raw = {}
        for stride in (8, 16, 32):
            raw[f'cls{stride}'] = np.full((1, 80, 4, 4), -20, np.float32)
            raw[f'reg{stride}'] = np.full((1, 4, 4, 4), 4, np.float32)
        raw['cls8'][0, 39, 2, 1] = 0
        rows = top_bottle(raw, dict(width=180, height=180, sx=4, sy=4))
        self.assertEqual(rows, [[39, .5, 71., 3., 73., 5.]])

    def test_unlabelled_is_not_false_positive(self):
        k = (1, 0)
        data = {k: dict(strong=[], extra={'weak10': WEAK})}
        values = bottle.stats([k], data, {1: dict(class_id=45)}, {k: WEAK[2:]}, 'weak10')
        self.assertEqual((values['off_target_class'], values['added'], values['hits']), (1, 1, 0))


if __name__ == '__main__':
    unittest.main()
