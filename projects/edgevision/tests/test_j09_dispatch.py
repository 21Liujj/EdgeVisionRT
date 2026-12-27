"""Host contract tests. Vision, the C ABI and clocks are fixtures, never hardware."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'agent')]
import j09_dispatch as dispatch


class Plans(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / 'inputs.jsonl'
        self.plan = self.root / 'plan.json'
        self.videos = {k: {'image_sha256': k * 64} for k in 'abc'}
        self.samples, self.rows, self.values = {}, [], {}
        for i, (key, value) in enumerate(zip('aaaabbcc', (2, 0, 1, 1, 2, 0, 2, 2))):
            sid = f'{i:016x}'
            self.samples[sid] = key
            self.rows.append(dict(sample_id=sid, task=f'指令 {i}', layout='six',
                                  image_sha256=self.videos[key]['image_sha256']))
            self.values[sid] = value

    def write(self, rows=None, **changes):
        data = b''.join((json.dumps(r) + '\n').encode() for r in (self.rows if rows is None else rows))
        self.manifest.write_bytes(data)
        info = dict(inputs_sha256=hashlib.sha256(data).hexdigest(), model='Qwen3-VL-2B-Instruct',
                    profiles=self.values)
        info.update(changes)
        self.plan.write_text(json.dumps(info), encoding='utf-8')

    def read(self):
        return dispatch.plans(self.root, self.plan, self.samples, self.videos)

    def test_priority_then_balanced_then_unanimous_eco(self):
        for rows in (self.rows, reversed(self.rows)):
            self.write(rows)
            # Tied profiles use the smallest sample ID and its own instruction.
            self.assertEqual(self.read(), {
                'a': (1, f'{2:016x}', '指令 2'),
                'b': (0, f'{5:016x}', '指令 5'),
                'c': (2, f'{6:016x}', '指令 6'),
            })

    def test_binding_coverage_and_profile_type(self):
        self.write()
        self.manifest.write_bytes(self.manifest.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'unbound plan'):
            self.read()
        sid = self.rows[0]['sample_id']
        invalid = [dict(model='other'), dict(profiles={}), dict(profiles=dict(self.values, extra=0))]
        invalid += [dict(profiles={**self.values, sid: v}) for v in (True, 1.0, -1, 3, '1', None)]
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.write(**changes)
                self.read()
        self.plan.write_bytes(b'{"profiles": {}, "profiles": {}}')
        with self.assertRaisesRegex(ValueError, 'DUPLICATE_JSON_KEY'):
            self.read()

    def test_rebound_wrong_panel_task_or_sample(self):
        for changes in (dict(layout='last'), dict(image_sha256='b' * 64), dict(task='  '),
                        dict(sample_id=self.rows[1]['sample_id']), dict(sample_id='f' * 16),
                        dict(label=5)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.write([{**self.rows[0], **changes}, *self.rows[1:]])
                self.read()


class Telemetry(unittest.TestCase):
    def test_stale_and_future_become_unknown_not_zero(self):
        sensors = dispatch.Sensors()
        sample = dict(sampled_mono_ns=2_000_000_000, cpu_percent=12.8,
                      temp_c=51.1, mem_available_mib=5000)
        sensors.source = Mock()
        sensors.source.sample.return_value = sample
        with patch.object(dispatch, 'gpu_load', return_value=0):
            sensors.sample()
        for delta in (-1, 0, 1_000_000_000, 1_000_000_001):
            with self.subTest(delta=delta), patch.object(dispatch.time, 'monotonic_ns',
                                                        return_value=sample['sampled_mono_ns'] + delta):
                row = sensors.read()
                if 0 <= delta <= 1_000_000_000:
                    self.assertEqual(dispatch.counters(row), (13, 0, 51, 5000))
                else:
                    self.assertEqual(row, {})
                    self.assertEqual(dispatch.counters(row), (-1,) * 4)
        self.assertEqual(dispatch.counters({'gpu_percent': None, 'cpu_percent': 0}), (0, -1, -1, -1))


class Dispatch(unittest.TestCase):
    def setUp(self):
        self.cv = MagicMock()
        self.cv.cvtColor.return_value = 'gray'
        self.yolo, chw = MagicMock(), MagicMock()
        chw[None].astype.return_value = 127.5
        self.yolo.letterbox.return_value = chw, 'geometry'
        self.yolo.decode.return_value = [(0, 41, .8, 1, 1, 10, 10), (1, 39, .9, 5, 1, 5, 8)]
        self.choose = Mock(return_value=dispatch.DETECT)
        self.infer = Mock(return_value='raw')
        self.clock = Mock(return_value=2_000_000)
        clock = patch.object(dispatch, 'time', SimpleNamespace(monotonic_ns=self.clock))
        clock.start()
        self.addCleanup(clock.stop)

    def make(self, mode='O1', profile=1):
        with patch.dict(sys.modules, cv2=self.cv, numpy=SimpleNamespace(float32=float),
                        yolo_reference=self.yolo):
            return dispatch.Dispatcher(self.choose, mode, profile, self.infer)

    def step(self, d, i, last=False, due=1_000_000):
        return d.step('frame', i, last, due, 1, {'gpu_percent': 45}, True)

    def test_abi_detection_empty_fixed_stride_and_cost(self):
        d = self.make('B1')
        self.clock.side_effect = [2_000_000, 3_000_000, 8_000_000, 9_000_000]
        self.yolo.decode.return_value = []
        self.assertEqual(self.step(d, 0), ('detect', 0, 1000))
        self.choose.assert_called_once_with(1, 0, 0, 16, 1, 1000, 13000, -1, 45, -1, -1, 0)
        self.infer.assert_called_once_with(.5)
        self.assertEqual(d.cost_us, 12000)
        self.choose.return_value = dispatch.TRACK | 4
        self.assertEqual(self.step(d, 1), ('track', 5, 8000))
        self.assertEqual(d.skipped, 1)
        self.assertEqual(d.tracks, [])
        self.infer.assert_called_once()

    def test_confirmed_flow_and_same_frame_fallback(self):
        d = self.make()
        for i in range(3):
            self.step(d, i)
        self.assertEqual(len(d.tracks), 1)
        self.assertTrue(d.tracks[0]['confirmed'])
        self.choose.return_value = dispatch.TRACK
        with patch.object(dispatch.lk, 'transport', side_effect=[(d.tracks, 'track'), (None, 'flow')]):
            self.assertEqual(self.step(d, 3)[0], 'track')
            self.assertEqual(self.choose.call_args.args[3], 16 | 2 | 1)
            self.assertEqual((d.skipped, self.infer.call_count), (1, 3))
            self.assertEqual(self.step(d, 4)[0], 'flow')
            self.assertEqual(self.choose.call_args.args[2], 1)
            self.assertEqual((d.skipped, self.infer.call_count), (0, 4))
            self.assertEqual(d.tracker.active[1]['end'], 4)

    def test_protection_hold_and_frame_gap(self):
        d = self.make('O2')
        roi = self.cv.absdiff.return_value.__getitem__.return_value
        roi.size = 81
        self.cv.mean.side_effect = [(6.0,), (0.0,), (0.0,)]
        for i in range(4):
            self.step(d, i)
        self.assertEqual([bool(c.args[3] & 8) for c in self.choose.call_args_list],
                         [False, True, True, False])
        self.assertEqual(self.choose.call_args.args[-1], 1)
        previous = d.tracker
        d.skipped, d.hold = 2, 1
        self.step(d, 6, last=True)
        self.assertIsNot(previous, d.tracker)
        self.assertEqual(self.choose.call_args.args[2:4], (0, 16 | 4))
        self.assertFalse(d.tracks[0]['confirmed'])

    def test_drop_clears_tracking_without_inference(self):
        d = self.make()
        self.step(d, 0)
        d.skipped, d.hold = 1, 2
        self.choose.return_value = dispatch.DROP | 4 | 16
        self.assertEqual(self.step(d, 1), ('drop', 22, 1000))
        self.assertEqual((d.skipped, d.hold, d.gray, d.tracks), (0, 0, None, []))
        self.assertEqual(d.tracker.active, {})
        self.infer.assert_called_once()

    def test_reject_invalid_decisions_and_frame_order(self):
        for rc in (-1, 3, 7):
            self.choose.return_value = rc
            with self.subTest(rc=rc), self.assertRaisesRegex(ValueError, 'policy rejected'):
                self.step(self.make(), 0)
        self.infer.assert_not_called()
        self.choose.reset_mock()
        with self.assertRaisesRegex(ValueError, 'early frame'):
            self.step(self.make(), 0, due=2_000_001)
        self.choose.assert_not_called()
        self.choose.return_value = dispatch.DETECT
        d = self.make()
        self.step(d, 1)
        for i in (1, 0):
            with self.assertRaisesRegex(ValueError, 'duplicate frame'):
                self.step(d, i)
        self.infer.assert_called_once()


if __name__ == '__main__':
    unittest.main()
