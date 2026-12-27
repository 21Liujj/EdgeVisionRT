"""Blind J13 hints with synthetic detections. No hardware or model."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import j13_flow as flow
import j13_flow_bag as bag
from j13_hints import Hints
import j13_resident as resident


class HintTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.mapping, self.rows, self.frames = [], [], []
        self.map_path = self.root/'mapping.json'
        self.tracks = self.root/'tracks.jsonl'
        for j, key in enumerate(('a'*64, 'a'*64, 'b'*64)):
            image = resident.bridge.digest(key.encode())
            (self.root/(image+'.jpg')).write_bytes(key.encode())
            sid = f'{j:016x}'
            self.rows.append(dict(sample_id=sid, image_sha256=image, task=f'Private {j}', layout='six'))
            self.mapping.append(dict(sample_id=sid, video_sha256=key, image_sha256=image,
                                     frames=6, indices=list(range(6)), penultimate_gap=True))
        for key, meta in flow.index(self.mapping)[0].items():
            tracker = flow.Tracker()
            for i in range(6):
                ds = [[k, cls, .8, 10+i, 20, 30+i, 40] for k, cls in enumerate([0, 1, 39, 41, 45])
                      if key.startswith('a') and i < [6, 5, 4, 3, 2][k]]
                self.frames.append(dict(session=key, frame_id=i, generation=1, t_ns=flow.stamp(meta, i),
                                        size=[320, 192], hands=[], tracks=tracker.step(i, ds)))
        self.freeze()

    def freeze(self):
        self.map_path.write_text(json.dumps(self.mapping))
        self.tracks.write_text(''.join(json.dumps(f)+'\n' for f in self.frames))
        summary = dict(tracks_sha256=flow.digest(self.tracks), mapping_sha256=flow.digest(self.map_path),
                       videos=2, tasks=3, frames=len(self.frames), boxes=sum(len(f['tracks']) for f in self.frames),
                       empty_frames=sum(not f['tracks'] for f in self.frames))
        (self.root/'summary.json').write_text(json.dumps(summary))

    def test_blind_fixed_text_and_wire(self):
        a, b, c = Hints(self.root, self.rows).text.values()
        self.assertEqual(a, b)
        self.assertEqual(len(a), len(c))
        self.assertTrue(a.isascii())
        self.assertIn('cup 3 hits, f0(20,30) to f2(22,30)', a)
        self.assertIn('bottle 4 hits', a)
        self.assertNotIn('bicycle', a)
        self.assertNotIn('Private', a)
        self.assertIn('No track', c)
        row = self.rows[0]
        expected = resident.pilot.message(row, self.root, 'rid')
        self.assertEqual(resident.encode(row, self.root, 'rid'),
                         (json.dumps(expected, ensure_ascii=False)+'\n').encode())
        expected['messages'][1]['text'] += '\n' + a
        self.assertEqual(json.loads(resident.encode(row, self.root, 'rid', hint=a)), expected)

    def test_bag_final_frame_and_gap(self):
        hints = Hints(self.root, self.rows)
        predictions = [dict(sample_id=row['sample_id'], prediction=v)
                       for row, v in zip(self.rows, [1, 5, 'UNKNOWN'])]
        stats = hints.write(self.root, predictions)
        self.assertEqual(stats['samples_with_tracks'], 2)
        grouped = bag.read_decisions(self.root/'decisions.jsonl', flow.digest(self.tracks))
        self.assertEqual(grouped['a'*64][0]['last_frame_t_ns'], 600000000)
        self.assertEqual(grouped['b'*64][0]['tracks_used'], 0)
        self.assertEqual(len(list(bag.timeline(self.tracks, grouped))), 15)

    def test_changed_files(self):
        for path in (self.map_path, self.tracks):
            hints = Hints(self.root, self.rows)
            path.write_bytes(path.read_bytes().replace(b': ', b':'))
            with self.assertRaises(ValueError):
                Hints(self.root, self.rows)
            with self.assertRaisesRegex(ValueError, 'DETECTIONS_CHANGED'):
                hints.write(self.root, [])
            self.freeze()

    def test_wrong_sample_or_image(self):
        for changes in [dict(sample_id='d'*16), dict(image_sha256='c'*64), dict(layout='last')]:
            with self.assertRaises(ValueError):
                Hints(self.root, [dict(self.rows[0], **changes)]+self.rows[1:])

    def test_invalid_but_rehashed_tracks(self):
        original = self.frames[2]
        for delta in [dict(generation=2), dict(frame_id=1), dict(t_ns=4), dict(session='b'*64),
                      dict(tracks=original['tracks']*2)]:
            self.frames[2] = dict(original, **delta)
            self.freeze()
            with self.assertRaises(ValueError):
                Hints(self.root, self.rows)
        self.frames[2] = original
        self.frames.pop()
        self.freeze()
        with self.assertRaises(ValueError):
            Hints(self.root, self.rows)


if __name__ == '__main__':
    unittest.main()
