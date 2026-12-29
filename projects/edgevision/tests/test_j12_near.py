"""Near-field checks, no engine, camera, OpenCV or data required."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from j09_board import Board, Scheduler
from j12_map import Pair, Surface
import j12_near as near


def surface(raw, i=0, units=1000):
    pair = Pair(raw, i, units, True, matched_by_manifest=True)
    return Surface().step(i, raw.shape, pair)


class NearTests(unittest.TestCase):
    def test_boundaries(self):
        # 10x10 pixels per cell. 50 valid pixels need five close returns.
        raw = np.full((120, 160), 1001, np.uint16)
        raw[:5, :30] = 65535
        raw[5, :5] = 1000
        raw[5, 10:14] = 999
        raw[5, 20:30] = 1
        raw[6, 20] = 0
        row = surface(raw)
        for mode in ('loop', 'batch'):
            result = near.NearGrid(mode).step(0, row)
            np.testing.assert_array_equal(result['grid'][0, :4], [1, 0, -1, 0])
            self.assertFalse(result['grid'].flags.writeable)
        self.assertFalse(row['map_m'].flags.writeable)

    def test_raw_equivalence(self):
        rng = np.random.default_rng(87)
        for scale in (5000, 1000):
            for shape in ((12, 16), (48, 80), (480, 640)):
                raw = rng.choice([0, 65535, 1, scale-1, scale, scale+1, 65534], size=shape)
                raw = raw.astype(np.uint16)
                row = surface(raw, units=scale)
                expected = near.reference(raw, scale)
                for mode in ('loop', 'batch'):
                    np.testing.assert_array_equal(near.NearGrid(mode).step(0, row)['grid'], expected)

    def test_never_reuse(self):
        raw = np.ones((24, 32), np.uint16)
        op = near.NearGrid()
        self.assertTrue(op.step(0, surface(raw))['valid'])
        self.assertEqual(op.step(0, surface(raw))['reason'], 'STALE_FRAME')
        self.assertEqual(op.step(1, surface(raw, 0))['reason'], 'FRAME_MISMATCH')
        self.assertEqual(op.step(2, surface(raw*0, 2))['reason'], 'NO_DEPTH')
        raw[::2, :] = 0
        raw[:, ::2] = 0
        bad = op.step(3, surface(raw, 3))
        self.assertEqual((bad['valid'], bad['grid'], bad['reason']), (False, None, 'LOW_COVERAGE'))
        self.assertTrue(op.step(4, surface(raw+1, 4))['valid'])

    def test_bad_map_or_relative(self):
        raw = np.full((12, 16), 1250, np.uint16)
        row = surface(raw)
        for invalid in (dict(frame_id=0, valid=True, relative_inv=row['map_m']),
                        dict(row, pairing=None), dict(row, valid_pixels=0),
                        dict(row, map_m=row['map_m'].copy()), surface(raw[:, :-1])):
            self.assertIsNone(near.NearGrid().step(0, invalid)['grid'])
        for bad in (np.nan, np.inf, -1):
            z = row['map_m'].copy()
            z[-1, -1] = bad
            z.flags.writeable = False
            self.assertEqual(near.NearGrid().step(0, dict(row, map_m=z))['reason'], 'BAD_DEPTH')

    def test_board_callback_and_recovery(self):
        runner = Board('object_depth', detect=lambda _: ())
        plan = Scheduler(runner.periods, 'spread', 30, dict.fromkeys(runner.periods, 0))
        op, seen = near.NearGrid(), []

        def publish(i, task, row):
            if task == 'depth':
                seen.append(op.step(i, row))

        pair = Pair(np.ones((24, 32), np.uint16), 0, 1000, True, 0, 19999)
        bgr = np.zeros((24, 32, 3), np.uint8)
        for i, current in enumerate((pair, None, replace(pair, frame_id=2, depth_us=20000),
                                     replace(pair, frame_id=3, depth_us=21000, color_us=20000))):
            runner.step(plan, bgr, i, 0, current, publish)
        self.assertEqual([v['reason'] for v in seen], ['OK', 'NO_SENSOR', 'SKEW', 'OK'])
        self.assertTrue(all(v['grid'] is None for v in seen[1:3]))

    def test_report_and_corruption(self):
        import json
        path = Path(__file__).resolve().parents[1]/'evidence/2026-12-30/j12-near-windows.json'
        if not path.is_file():
            self.skipTest('Windows report not installed')
        report = json.loads(path.read_bytes())
        self.assertEqual(sum(v['cells'] for v in near.verify(report).values()), 6720)
        for key in ('frames', 'trials', 'summary'):
            bad = deepcopy(report)
            if key == 'frames':
                bad['data']['tum']['frames'][1]['near'] += 1
            elif key == 'trials':
                bad['data']['redwood']['trials'][0]['wall_ns'].pop()
            else:
                bad['summary']['tum']['batch']['p95_ns'] += 1
            self.assertRaises(ValueError, near.verify, bad)


if __name__ == '__main__':
    unittest.main()
