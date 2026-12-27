"""Exercise lazy engine binding and shared-frame scheduling without CUDA or media."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import j09_specialists as tool


def frame(value=0):
    return memoryview(bytearray([value]*1800)).cast('B', shape=(20, 30, 3))


def engine(name, size, outputs):
    obj = Mock()
    obj.names = [name, *outputs]
    obj.outputs = outputs
    obj.engine.get_tensor_shape.return_value = (1, 3, size, size)
    obj.engine.get_tensor_dtype.return_value = 'float32'
    obj.return_value = outputs
    return obj


class Specialists(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.files = {k: Path(tmp.name)/(k+'.engine') for k in ('pose', 'det', 'kpt', 'segment')}
        for path in self.files.values():
            path.write_bytes(b'fixture')
        self.pose = engine('images', 640, {'output0': SimpleNamespace(shape=(1, 56, 8400))})
        self.kpt = engine('input', 256, {n: SimpleNamespace(shape=(1, 21, 512)) for n in ('simcc_x', 'simcc_y')})
        self.det = Mock(engine=engine('input', 320, {'1462': None, '1465': None}))
        self.det.return_value = [dict(box=[1, 2, 10, 12], score=.81)]
        fields = ['mask_feat'] + [f'{h}{s}' for h in ('cls', 'reg', 'kernel') for s in (8, 16, 32)]
        self.seg = Mock(engine=engine('input', 640, dict.fromkeys(fields)))
        self.mask = SimpleNamespace(shape=(20, 30), sum=lambda: 15)
        self.seg.return_value = ([dict(score=.2), dict(score=.8, class_id=41,
                                                     box=[2, 3, 12, 14], mask=self.mask)], {})
        self.trt = Mock(Engine=Mock(side_effect=lambda p: {'pose': self.pose, 'kpt': self.kpt}[p.stem]))
        self.trt.trt.DataType.FLOAT = 'float32'
        self.person = dict(box=[0, 1, 20, 19], score=.91, keypoints=[[2, 4, .8]]*17)

        def keypoints(runner, image, roi):
            runner('crop')
            return [(2, 3)]*21, [.3]*5 + [.1]*16

        self.j03 = SimpleNamespace(
            pose_preprocess=Mock(return_value=('tensor', 'geometry')),
            pose_decode=Mock(return_value=[self.person]),
            hand_detect=lambda runner, image, conf: runner(image),
            hand_keypoints=Mock(side_effect=keypoints), Roi=Mock(),
            box_iou=lambda a, b: float(a == b))
        self.wrists = Mock(return_value=[[1, 2, 10, 12], [15, 2, 23, 17]])
        self.pipeline = Mock(return_value=self.seg)
        modules = patch.dict(sys.modules, {
            'j03_pose': self.j03,
            'j03_eval': SimpleNamespace(wrist_boxes=self.wrists),
            'j03_detector_trt': SimpleNamespace(BOXES='1462', SCORES='1465',
                                               SubgraphDetector=Mock(return_value=self.det)),
            'j04_optimize': SimpleNamespace(Pipeline=self.pipeline),
            'edgevision_perception.trt_runner': self.trt})
        modules.start()
        self.addCleanup(modules.stop)

    def test_pose_and_wrist_share_one_inference_in_either_order(self):
        image = frame()
        for order in (('hand', 'pose'), ('pose', 'hand')):
            with self.subTest(order=order), tool.Specialist(dict(self.files, wrist=True)) as s:
                self.assertFalse(s.models)
                a, b = [s.step(task, image, 7) for task in order]
                self.assertFalse(a['cache_hit'])
                self.assertEqual(b['cache_hit'], order[1] == 'pose')
                people, hands = (a, b) if a['task'] == 'pose' else (b, a)
                self.assertEqual(people['items'], [self.person])
                self.assertEqual([h['source'] for h in hands['items']], ['detector', 'wrist'])
                self.assertEqual(hands['items'][0]['valid_points'], 5)
                self.assertIsNone(hands['items'][1]['score'])
                self.assertEqual(len(hands['items'][1]['keypoints']), 21)
                hands['items'].clear()
                retry = s.step('hand', frame(), 7)
                self.assertTrue(retry['cache_hit'])
                self.assertEqual(retry['count'], 2)
                self.assertGreaterEqual(retry['elapsed_us'], 0)
                self.pose.assert_called_once_with({'images': 'tensor'})
                self.assertEqual(self.kpt.call_count, 2)
                self.det.assert_called_once()
                self.pipeline.assert_not_called()
                self.trt.build.assert_not_called()
                for model in (self.pose, self.det, self.kpt):
                    model.reset_mock()

    def test_segment_returns_numeric_geometry_and_waits_on_close(self):
        s = tool.Specialist({'segment': str(self.files['segment'])})
        reply = s.step('segment', frame(), 0)
        self.assertEqual(json.loads(json.dumps(reply))['items'],
                         [dict(class_id=41, score=.8, box=[2, 3, 12, 14], mask_pixels=15)])
        self.assertTrue(s.step('segment', frame(), 0)['cache_hit'])
        self.pipeline.assert_called_once_with(self.files['segment'].resolve(), 'gpu-pre')
        self.seg.assert_called_once()
        self.trt.Engine.assert_not_called()
        s.close()
        s.close()
        self.seg.engine.stream.synchronize.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, 'CLOSED'):
            s.step('segment', frame(), 1)

    def test_frame_identity_staleness_and_generation_reset(self):
        image = frame()
        with tool.Specialist(self.files) as s:
            s.step('pose', image, 20)
            image[0, 0, 0] = 45
            with self.assertRaisesRegex(ValueError, 'CONTENT_CHANGED'):
                s.step('hand', image, 20)
            self.det.assert_not_called()
            for i in (19, -1, True):
                with self.assertRaises(ValueError):
                    s.step('pose', image, i)
            with self.assertRaisesRegex(ValueError, 'BGR'):
                s.step('pose', memoryview(b'bad'), 21)
            self.assertFalse(s.step('pose', image, 21)['cache_hit'])
            s.reset()
            self.assertFalse(s.step('pose', image, 0)['cache_hit'])
            self.assertEqual(self.pose.call_count, 3)
            self.trt.Engine.assert_called_once()

    def test_hand_only_no_keypoints_on_empty_and_det_only_mode(self):
        with tool.Specialist({'det': self.files['det']}) as s:
            result = s.step('hand', frame(), 0)
            self.assertNotIn('keypoints', result['items'][0])
        self.det.return_value = []
        with tool.Specialist(self.files) as s:
            self.assertEqual(s.step('hand', frame(), 0)['items'], [])
            self.assertTrue(s.step('hand', frame(), 0)['cache_hit'])
        self.trt.Engine.assert_not_called()
        self.wrists.assert_not_called()

    def test_cross_thread_calls_cannot_load_or_release(self):
        with tool.Specialist(self.files) as s, ThreadPoolExecutor(max_workers=1) as pool:
            for method, args in ((s.step, ('pose', frame(), 0)), (s.reset, ()), (s.close, ())):
                with self.assertRaisesRegex(RuntimeError, 'THREAD'):
                    pool.submit(method, *args).result()
            self.trt.Engine.assert_not_called()
            self.assertEqual(s.step('pose', frame(), 0)['count'], 1)

    def test_no_build_and_reject_misconfigured_engines(self):
        for bad in ({'download': True}, {'kpt': self.files['kpt']}, {'wrist': True},
                    {'pose': self.files['pose'].parent}, {'pose': self.files['pose'].with_suffix('.missing')}):
            with self.assertRaises((ValueError, FileNotFoundError)):
                tool.Specialist(bad)
        with tool.Specialist({'pose': self.files['pose']}) as s:
            for task in ('segment', 'hand', 'unknown'):
                with self.assertRaises(ValueError):
                    s.step(task, frame(), 0)
            self.trt.Engine.assert_not_called()
            self.pose.outputs['output0'].shape = (1, 84, 8400)
            with self.assertRaisesRegex(ValueError, 'POSE_OUTPUT'):
                s.step('pose', frame(), 0)
            self.pose.assert_not_called()
        self.trt.build.assert_not_called()

    def test_invalid_mask_and_nonfinite_geometry_not_cached(self):
        with tool.Specialist(self.files) as s:
            self.mask.shape = (10, 10)
            with self.assertRaisesRegex(ValueError, 'MASK_SHAPE'):
                s.step('segment', frame(), 1)
            self.person['score'] = float('nan')
            with self.assertRaises(ValueError):
                s.step('pose', frame(), 2)
            self.assertFalse(s.cache)


if __name__ == '__main__':
    unittest.main()
