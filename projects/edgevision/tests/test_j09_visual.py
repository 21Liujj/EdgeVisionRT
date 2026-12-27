"""Exercise the real scheduler and tracker with CPU-only frame and detector doubles."""
from itertools import count
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import j09_adaptive
import j09_visual as visual


CUP = [0, 41, .9, 10, 20, 30, 40]
BOTTLE = [1, 39, .8, 50, 20, 60, 40]


class Policy(unittest.TestCase):
    def test_guard_edges_and_priority(self):
        self.assertIsNone(visual.guard([.079, .451], {41}, {41, 45}))
        for score in (.08, .25, .45):
            self.assertEqual(visual.guard([0, score], set(), set()), 'uncertain')
        self.assertEqual(visual.guard([.2], {41, 39}, {39}), 'loss')
        self.assertIsNone(visual.guard([], set(), set()))

    def test_nearest_rank_not_interpolation(self):
        data = list(range(100, 0, -1))
        self.assertEqual(visual.distribution(data), dict(n=100, mean=50.5, p50=50, p95=95, p99=99))
        self.assertEqual(data[0], 100)
        self.assertEqual(visual.distribution([44, 2]), dict(n=2, mean=23, p50=2, p95=44, p99=44))
        self.assertEqual(visual.distribution([7]), dict(n=1, mean=7, p50=7, p95=7, p99=7))

    def test_save_service_rounding_and_live_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = 'a'*64
            videos = {key: dict(frames=2, penultimate_gap=True)}
            track = dict(track_id=77, class_id=41, box=CUP[3:], confirmed=False, score=None)
            frames = [(key, 0, 'yolo', 'required', [], dict(service=1000)),
                      (key, 1, 'lk', 'track', [track], dict(service=1001, propagate=400))]
            report = visual.save(root, frames, videos, (180, 320), False)
            rows = [json.loads(line) for line in (root/'predictions.jsonl').read_bytes().splitlines()]
            self.assertEqual([r['age_us'] for r in rows], [1, 2])
            self.assertEqual(rows[1]['boxes'], [[41, *CUP[3:]]])
            self.assertEqual(report['empty_frames'], 1)
            self.assertEqual(report['stages_ms']['propagate']['n'], 1)
            self.assertEqual(report['stages_ms']['service']['p95'], .001001)
            visual.save(root, frames, videos, (192, 320), True)
            last = json.loads((root/'tracks.jsonl').read_bytes().splitlines()[1])
            self.assertEqual(last['tracks'], [track])
            self.assertEqual((last['size'], last['t_ns']), ([320, 192], 200_000_000))
            with self.assertRaises(FileExistsError):
                visual.save(root, frames, videos, (180, 320), False)


class VisionSteps(unittest.TestCase):
    def replace(self, patcher):
        value = patcher.start()
        self.addCleanup(patcher.stop)
        return value

    def setUp(self):
        # Frame numbers stand in for pixels, preserving input identity through normalization.
        self.height = 180
        self.cv = Mock(COLOR_BGR2GRAY='gray', COLOR_BGR2RGB='rgb')
        self.cv.cvtColor.side_effect = lambda value, op: (
            SimpleNamespace(value=value, shape=(self.height, 320)) if op == 'gray' else value)

        def letterbox(value):
            pixels = MagicMock()
            pixels[None].astype.return_value = 255*value
            return pixels, value

        self.replace(patch.dict(sys.modules, cv2=self.cv, numpy=SimpleNamespace(float32=float),
                                yolo_reference=SimpleNamespace(letterbox=letterbox)))
        self.replace(patch.object(visual, 'CLOCK', side_effect=count(1000, 10).__next__))
        self.lk = self.replace(patch.object(visual.motion, 'transport', side_effect=self.move))
        self.template = self.replace(patch.object(visual.motion, 'template', side_effect=self.move))
        self.legacy = self.replace(patch.object(j09_adaptive, 'transport', side_effect=self.move))
        self.detections, self.scores, self.inferred, self.moved = {}, {}, [], []

    def infer(self, value):
        self.inferred.append(value)
        raw = Mock(frame=value)
        raw.reshape.return_value = {
            4+cls: Mock(max=Mock(return_value=self.scores.get((value, cls), .9))) for cls in visual.WATCH}
        return raw

    def decode(self, raw, geom):
        self.assertEqual(raw.frame, geom)
        return self.detections.get(geom, [CUP])

    def move(self, cv, np, old, current, tracks, **kwargs):
        self.moved.append((old.value, current.value))
        return [dict(t, score=None) for t in tracks], 'track'

    def runner(self, mode):
        return visual.Vision(mode, self.infer, self.decode)

    def stable(self, mode):
        runner = self.runner(mode)
        for i, reason in enumerate(('required', 'unstable', 'unstable')):
            self.assertEqual(runner.step(i, i, False)[:2], ('yolo', reason))
        self.assertTrue(runner.tracks[0]['confirmed'])
        return runner

    def test_online_prefix_uses_only_previous_and_current_frames(self):
        runner = self.stable('L')
        for i in (3, 4):
            self.assertEqual(runner.step(i, i, False), ('lk', 'track', {'propagate': 10}))
            self.assertEqual(self.inferred, [0, 1, 2])
            self.assertEqual(self.moved[-1], (i-1, i))
            self.assertEqual(runner.tracker.active[1]['hits'], 3)
        self.assertEqual(runner.step(5, 5, False)[:2], ('yolo', 'periodic'))
        self.assertEqual(runner.step(6, 6, True)[:2], ('yolo', 'required'))
        self.assertEqual(self.inferred, [0, 1, 2, 5, 6])
        self.assertEqual(self.moved, [(2, 3), (3, 4)])
        self.cv.VideoCapture.assert_not_called()

    def test_guard_uses_last_inference_without_turning_scores_into_boxes(self):
        self.scores[2, 45] = .08
        runner = self.stable('G')
        self.assertEqual([r['class_id'] for r in runner.tracks], [41])
        self.assertEqual(runner.step(3, 3, False)[:2], ('yolo', 'uncertain'))
        self.assertEqual(runner.step(4, 4, False)[:2], ('lk', 'track'))
        self.assertEqual(self.inferred, [0, 1, 2, 3])

    def test_lost_cup_refreshes_even_when_bottle_is_stable(self):
        self.detections.update({0: [CUP, BOTTLE], 1: [CUP, BOTTLE], 2: [BOTTLE], 3: [BOTTLE]})
        runner = self.stable('G')
        self.assertEqual(runner.step(3, 3, False)[:2], ('yolo', 'loss'))
        self.assertEqual(runner.step(4, 4, False)[:2], ('lk', 'track'))
        self.assertEqual([t['class_id'] for t in runner.tracks], [39])

    def test_empty_detections_and_fixed_stride(self):
        self.detections.update({0: [], 1: [[0, 41, .8, 4, 5, 4, 7]]})
        runner = self.runner('L')
        runner.step(0, 0, False)
        self.assertEqual(runner.step(1, 1, False)[:2], ('yolo', 'unstable'))
        self.assertEqual(runner.tracks, [])
        self.assertEqual(runner.step(2, 2, False)[:2], ('yolo', 'unstable'))
        stride = self.runner('B1')
        stride.step(0, 0, False)
        for i in (1, 2):
            self.assertEqual(stride.step(i, i, False)[:2], ('lk', 'track'))
            self.assertEqual(stride.tracks, [])
        self.assertEqual(stride.step(3, 3, False)[:2], ('yolo', 'stride'))
        self.lk.assert_not_called()

    def test_clip_boundary_gap_and_duplicate_frame_ids(self):
        runner = self.stable('G')
        runner.step(3, 3, False)
        for late in (3, 1):
            with self.assertRaisesRegex(ValueError, 'frame sequence'):
                runner.step(999, late, False)
        self.assertEqual((runner.old.value, runner.last, runner.skips), (3, 3, 1))
        self.assertEqual(runner.step(6, 6, False)[:2], ('yolo', 'required'))
        self.assertFalse(runner.tracks[0]['confirmed'])
        self.assertEqual((runner.skips, runner.tracker.active[1]['hits']), (0, 1))
        new = self.runner('G')
        self.assertEqual(new.step(100, 0, False)[:2], ('yolo', 'required'))
        self.assertEqual((runner.old.value, new.old.value), (6, 100))
        self.assertEqual(self.moved, [(2, 3)])
        self.assertEqual(self.inferred, [0, 1, 2, 6, 100])

    def test_template_failure_retries_same_frame_and_rejects_duplicate_ids(self):
        runner = self.stable('T')
        self.template.side_effect = None
        self.template.return_value = None, 'texture'
        src, reason, timing = runner.step(3, 3, False)
        self.assertEqual((src, reason, self.inferred[-1], runner.skips), ('yolo', 'texture', 3, 0))
        self.assertEqual(timing, dict(propagate=10, pre=10, trt_copy=10, decode=10, association=10))
        self.template.side_effect = self.move
        self.assertEqual(runner.step(4, 4, False)[:2], ('template', 'track'))
        self.template.side_effect = None
        self.template.return_value = runner.tracks*2, 'track'
        with self.assertRaisesRegex(ValueError, 'track identity'):
            runner.step(5, 5, False)
        self.lk.assert_not_called()

    def test_legacy_uses_input_height_and_baseline_always_detects(self):
        for self.height in (180, 192):
            runner = self.stable('B2')
            self.assertEqual(runner.step(3, 3, False)[:2], ('lk', 'track'))
        self.assertEqual((self.lk.call_count, self.legacy.call_count), (1, 1))
        self.assertTrue(self.lk.call_args.kwargs['strict'])
        baseline = self.runner('B0')
        for i in range(5):
            self.assertEqual(baseline.step(i, i, False)[:2], ('yolo', 'required'))
        self.assertIsNone(baseline.old)


if __name__ == '__main__':
    unittest.main()
