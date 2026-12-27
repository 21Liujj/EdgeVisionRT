"""J13 blind mapping and association contracts. No camera, decoder or GPU."""
from contextlib import nullcontext, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import j13_flow as flow


def box(x=0, cls=41):
    return [0, cls, .9, x, 0, x+13, 10]


def ids(tracks):
    return [t['track_id'] for t in tracks]


class Tracking(unittest.TestCase):
    def test_best_iou_wins_one_to_one(self):
        tracker = flow.Tracker()
        self.assertEqual(ids(tracker.step(0, [box(0), box(6)])), [1, 2])
        # All detections overlap both tracks. The closest two win, even
        # when the weaker detection is first in the input.
        self.assertEqual(ids(tracker.step(1, [box(3), box(6), box(0)])), [3, 2, 1])
        self.assertEqual(ids(tracker.step(2, [box(6)])), [2])

    def test_same_geometry_different_class(self):
        tracker = flow.Tracker()
        self.assertEqual(ids(tracker.step(0, [box()])), [1])
        self.assertEqual(ids(tracker.step(1, [box(cls=39)])), [2])
        self.assertEqual(ids(tracker.step(2, [box(cls=39), box()])), [2, 1])

    def test_iou_threshold_inclusive(self):
        self.assertEqual(flow.iou(box()[3:], box(7)[3:]), .3)
        self.assertEqual(flow.iou(box()[3:], box(13)[3:]), 0)
        for shift, expected in ((7, 1), (8, 2), (20, 2)):
            with self.subTest(shift=shift):
                tracker = flow.Tracker()
                tracker.step(0, [box()])
                self.assertEqual(ids(tracker.step(1, [box(shift)])), [expected])

    def test_misses_do_not_count_as_detections(self):
        tracker = flow.Tracker()
        tracker.step(0, [box()])
        for i in (1, 2):
            self.assertEqual(tracker.step(i, []), [])
        second = tracker.step(3, [box()])[0]
        self.assertEqual(second['track_id'], 1)
        self.assertFalse(second['confirmed'])
        self.assertTrue(tracker.step(4, [box()])[0]['confirmed'])
        for i in (5, 6, 7):
            self.assertEqual(tracker.step(i, []), [])
        fresh = tracker.step(8, [box()])[0]
        self.assertEqual(fresh['track_id'], 2)
        self.assertFalse(fresh['confirmed'])
        self.assertEqual(fresh['anchor_px'], [6.5, 10])


class BlindFlow(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root/'source.jsonl'
        self.out = self.root/'out'
        self.video = self.root/'rr00001.mp4'
        self.video.write_bytes(b'fixture bytes')
        self.meta = dict(sample_id='a'*16, video_sha256=flow.digest(self.video), frames=6,
                         indices=list(range(6)), image_sha256='c'*64, penultimate_gap=True)
        self.item = dict(self.meta, row=1, fps=10, pts_s=[0, .1, .2, .3, .4, .6],
                         reward=5, task='private', file_name='score_5.mp4')

    def prepare(self, *rows):
        self.source.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        flow.prepare(self.source, self.root, self.out)

    def test_deduplicate_and_strip_labels(self):
        (self.root/'rr00002.mp4').write_bytes(self.video.read_bytes())
        self.prepare(self.item, dict(self.item, sample_id='b'*16, row=2, reward=1))
        rows = json.loads((self.out/'mapping.json').read_bytes())
        self.assertEqual(rows, [self.meta, dict(self.meta, sample_id='b'*16)])
        self.assertEqual(len(list((self.out/'clips').iterdir())), 1)
        self.assertEqual(flow.stamp(self.meta, 4), 400000000)
        self.assertEqual(flow.stamp(self.meta, 5), 600000000)
        with self.assertRaises(FileExistsError):
            self.prepare(self.item)

    def test_reject_invalid_blind_rows(self):
        with self.assertRaises(ValueError):
            flow.index([])
        for delta in [dict(reward=1), dict(sample_id='bad'), dict(video_sha256='g'*64),
                      dict(image_sha256=''), dict(frames=5), dict(penultimate_gap=1),
                      dict(indices=[0, 1, 2, 2, 4, 5]), dict(indices=[0, 1, 2, 3, 4, 6]),
                      dict(indices=[0, True, 2, 3, 4, 5])]:
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                flow.index([dict(self.meta, **delta)])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            flow.index([self.meta, self.meta])
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            flow.index([self.meta, dict(self.meta, sample_id='b'*16, image_sha256='d'*64)])

    def test_reject_unaccounted_gap(self):
        with self.assertRaisesRegex(ValueError, 'PTS'):
            self.prepare(dict(self.item, penultimate_gap=False))

    def test_check_each_copy_even_for_reused_digest(self):
        (self.root/'rr00002.mp4').write_bytes(b'changed after indexing')
        with self.assertRaisesRegex(ValueError, 'digest'):
            self.prepare(self.item, dict(self.item, sample_id='b'*16, row=2))
        self.assertFalse((self.out/'mapping.json').exists())

    def test_detect_resets_confirmation_on_new_clip(self):
        # Isolate the actual detect() clip loop, including the end-of-file check.
        other = self.root/'rr00002.mp4'
        other.write_bytes(b'other bytes')
        self.prepare(self.item, dict(self.item, sample_id='b'*16, row=2,
                                     video_sha256=flow.digest(other), image_sha256='d'*64))
        cv, array, ptq, yolo = (MagicMock() for _ in range(4))
        cv.__version__ = 'fixture'
        frame = MagicMock(shape=(192, 320, 3))
        caps = [MagicMock(), MagicMock()]
        for cap in caps:
            cap.get.return_value = 10
            cap.read.side_effect = [(True, frame)]*6 + [(False, None)]
        cv.VideoCapture.side_effect = caps
        ptq.predict.return_value = nullcontext(MagicMock())
        yolo.letterbox.return_value = (MagicMock(), {})
        yolo.decode.return_value = [box()]
        det = self.root/'det'
        with patch.dict(sys.modules, cv2=cv, numpy=array, j01_ptq_eval=ptq, yolo_reference=yolo), \
                redirect_stdout(io.StringIO()):
            flow.detect(self.out/'mapping.json', self.out/'clips', self.source, det)
        rows = [json.loads(line) for line in (det/'tracks.jsonl').read_bytes().splitlines()]
        self.assertEqual(len(rows), 12)
        self.assertNotEqual(rows[0]['session'], rows[6]['session'])
        for offset in (0, 6):
            clip = rows[offset:offset+6]
            self.assertEqual([r['frame_id'] for r in clip], list(range(6)))
            self.assertEqual([r['tracks'][0]['confirmed'] for r in clip], [False]*2 + [True]*4)
            self.assertEqual(clip[0]['tracks'][0]['track_id'], 1)
            self.assertEqual(clip[-1]['t_ns'], 600000000)
        for cap in caps:
            cap.release.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()
