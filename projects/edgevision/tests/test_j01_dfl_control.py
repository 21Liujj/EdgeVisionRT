import json
from pathlib import Path
import sys
import unittest
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE/'tools'))
from j01_dfl_control import delta, summarize


class ControlTest(unittest.TestCase):
    def test_box_only(self):
        a = np.zeros((1, 84, 8400), dtype=np.float32)
        b = a.copy()
        b[0, 0, 10] = 3
        self.assertEqual(delta(a, b), dict(box_changed=1, box_max_px=3., score_changed=0,
                                          score_max=0., crossed=0))

    def test_strict_threshold(self):
        a = np.zeros((1, 84, 8400), dtype=np.float32)
        b = a.copy()
        a[0, 4, :3] = [.25, .2501, .249]
        b[0, 4, :3] = [.2501, .25, .25]
        self.assertEqual(delta(a,b)['crossed'], 2)
        b[0, 4, 0] = np.inf
        with self.assertRaises(ValueError):
            delta(a,b)

    def test_archived(self):
        path = HERE/'evidence/2026-12-30/j01-dfl-control.json'
        data = json.loads(path.read_bytes())
        for d in data.values():
            self.assertEqual(d['summary'], summarize(d['rows']))
        self.assertEqual(data['ort']['summary']['score_changed']['images'], 0)
        rows = data['trt']['rows']
        rows[-1]['id'] = rows[0]['id']
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_bad_crossing_count(self):
        row = dict(box_changed=0, box_max_px=0., score_changed=0, score_max=0., crossed=1)
        with self.assertRaises(ValueError):
            summarize([dict(row, id=i) for i in range(168)])


if __name__ == '__main__':
    unittest.main()
