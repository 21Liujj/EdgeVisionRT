"""Exercise J05 streaming I/O with deterministic frames and no models or devices."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
try:
    import cv2
except ImportError:
    cv2 = None
if cv2 is None:
    with patch.dict(sys.modules, cv2=Mock()):
        import j05_pipeline as tool
else:
    import j05_pipeline as tool


def image(index):
    return np.full((48, 64, 3), index, np.uint8)


class Capture:
    def __init__(self, count=9, fps=30):
        self.count = self.declared = count
        self.fps = fps
        self.reads = self.released = 0
        self.opened = True

    def isOpened(self):
        return self.opened and not self.released

    def get(self, prop):
        return {'fps': self.fps, 'count': self.declared}[prop]

    def read(self):
        if self.reads >= self.count:
            return False, None
        self.reads += 1
        return True, image(self.reads)

    def release(self):
        self.released += 1


class Streaming(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(images=None, video=self.root / 'clip.mp4', out=self.root / 'run',
                                    session='fixture', generation=1, fps=24, hand_dedup=.7)
        self.source, self.output = Capture(), Capture()
        self.writer = Mock()
        self.writer.isOpened.return_value = True
        self.written, self.inferred, self.ahead = [], [], []

        def write(frame):
            self.written.append(int(frame[0, 0, 0]))
            self.ahead.append(self.source.reads - len(self.written))

        def open_writer(path, codec, fps, size):
            Path(path).touch()
            self.fps = fps
            self.assertEqual(size, (64, 48))
            return self.writer

        def capture(path):
            if path == str(self.args.video):
                return self.source
            self.writer.release.assert_called_once()
            if not self.args.images:
                self.assertEqual(self.source.released, 1)
            return self.output

        self.writer.write.side_effect = write
        self.backend = SimpleNamespace(CAP_PROP_FPS='fps', CAP_PROP_FRAME_COUNT='count',
                                       VideoCapture=capture, VideoWriter=open_writer,
                                       VideoWriter_fourcc=lambda *a: 0, putText=lambda *a: None)

    def perceive(self, frame):
        self.inferred.append(int(frame[0, 0, 0]))
        return [], [], {'stage': 1.0}

    def execute(self, native=False):
        model = Mock(labels={'model': 'fixture'}, side_effect=self.perceive)
        with patch.object(tool, 'cv2', cv2 if native else self.backend), \
                patch.object(tool, 'Perception', return_value=model), redirect_stdout(io.StringIO()):
            tool.run(self.args)
        return json.loads((self.args.out / 'summary.json').read_bytes())

    def failure(self, message, error=RuntimeError):
        with self.assertRaisesRegex(error, message):
            self.execute()
        self.assertFalse((self.args.out / 'summary.json').exists())
        self.assertFalse((self.args.out / 'overlay.mp4').exists())
        if not self.args.images:
            self.assertEqual(self.source.released, 1)

    def test_warmup_then_ordered_stream_and_replay(self):
        report = self.execute()
        ids = list(range(1, 10))
        self.assertEqual(self.inferred, [1, 2, 3] + ids)
        self.assertEqual(self.written, ids)
        self.assertEqual(self.ahead, [2, 1] + [0] * 7)
        self.assertEqual((self.fps, report['input_fps'], report['overlay_fps']), (30, 30, 30))
        self.assertEqual((report['frames_in'], report['accepted'], report['overlay_frames']), (9, 9, 9))
        self.assertEqual(self.output.released, 1)
        self.assertTrue((self.args.out / 'overlay.mp4').is_file())
        cache = self.args.out / 'frames.jsonl'
        rows = [json.loads(line) for line in cache.read_bytes().splitlines()]
        self.assertEqual([r['frame_id'] for r in rows], ids)
        self.assertEqual([r['t_s'] for r in rows], [round(i / 30, 6) for i in range(9)])
        self.assertEqual([r['t_ns'] for r in rows], [round(i / 30 * 1e9) for i in range(9)])
        replay = self.root / 'replay'
        with redirect_stdout(io.StringIO()):
            tool.replay(SimpleNamespace(cache=cache, out=replay, fault=None, hand_dedup=.7))
        for name in ('frames', 'tracks', 'events', 'rejects'):
            filename = name + '.jsonl'
            self.assertEqual((self.args.out / filename).read_bytes(), (replay / filename).read_bytes())
        self.assertFalse((replay / 'overlay.mp4').exists())

    def test_fractional_video_fps(self):
        self.source.fps = self.output.fps = 30000 / 1001
        self.assertEqual(self.execute()['overlay_fps'], self.source.fps)
        self.assertEqual(self.fps, self.source.fps)

    def test_fps_fallback_and_short_clip(self):
        self.source, self.output = Capture(2, float('nan')), Capture(2, 24)
        self.assertEqual(self.execute()['input_fps'], 24)
        self.assertEqual(self.inferred, [1, 2, 1, 2])

    def test_image_order_and_fps(self):
        self.args.images = self.root
        for name in ('03.JPG', '01.png', '02.jpg', 'notes.txt'):
            (self.root / name).touch()
        self.backend.imread = lambda path: image(int(Path(path).stem))
        self.output = Capture(3, 24)
        self.assertEqual(self.execute()['overlay_frames'], 3)
        self.assertEqual(self.written, [1, 2, 3])
        self.assertEqual(self.fps, 24)

    def test_bad_image_and_empty_directory(self):
        self.args.images = self.root
        self.failure('NO_FRAMES', SystemExit)
        (self.root / 'bad.png').touch()
        self.backend.imread = lambda path: None
        self.failure('IMAGE_READ_FAILED')

    def test_reader_open_and_metadata_failures(self):
        self.source.opened = False
        self.failure('VIDEO_OPEN_FAILED')
        self.source = Capture(0)
        self.failure('VIDEO_FRAME_COUNT_UNAVAILABLE')
        self.source = Capture(fps=0)
        self.args.fps = -1
        self.failure('INVALID_FPS', ValueError)

    def test_input_truncated_during_stream(self):
        self.source.count = 5
        self.failure('VIDEO_READ_FAILED frame=6')
        self.writer.release.assert_called_once()
        self.assertEqual(self.written, [1, 2, 3, 4, 5])

    def test_unexpected_extra_frames(self):
        self.source.declared = 5
        self.failure('VIDEO_FRAME_COUNT_MISMATCH')
        self.writer.release.assert_called_once()

    def test_cannot_open_writer(self):
        self.writer.isOpened.return_value = False
        self.failure('OVERLAY_OPEN_FAILED')
        self.writer.release.assert_called_once()
        self.writer.write.assert_not_called()

    def test_write_failure(self):
        self.writer.write.side_effect = [None, False]
        self.failure('OVERLAY_WRITE_FAILED')
        self.writer.release.assert_called_once()

    def test_silent_frame_drop_on_encode(self):
        self.output.count = 8
        self.failure('VIDEO_READ_FAILED frame=9')
        self.assertEqual(self.output.released, 1)

    def test_wrong_encoded_rate(self):
        self.output.fps = 15
        self.failure('OVERLAY_FPS_MISMATCH')
        self.assertEqual(self.output.released, 1)

    def test_inference_exception_releases_writer_and_reader(self):
        original = self.perceive

        def fail(frame):
            if len(self.inferred) == 7:
                raise RuntimeError('MODEL_FAILURE')
            return original(frame)

        self.perceive = fail
        self.failure('MODEL_FAILURE')
        self.writer.release.assert_called_once()

    @unittest.skipIf(cv2 is None, 'OpenCV unavailable for native MP4 roundtrip')
    def test_native_mp4_roundtrip_without_models(self):
        writer = cv2.VideoWriter(str(self.args.video), cv2.VideoWriter_fourcc(*'mp4v'), 30, (64, 48))
        try:
            self.assertTrue(writer.isOpened(), 'mp4v encoder required')
            for i in range(12):
                writer.write(image(i))
        finally:
            writer.release()
        summary = self.execute(native=True)
        self.assertEqual(summary['overlay_frames'], 12)
        self.assertAlmostEqual(summary['overlay_fps'], 30, places=3)


if __name__ == '__main__':
    unittest.main()
