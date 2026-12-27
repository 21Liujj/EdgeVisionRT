"""Synthetic Primary annotations and frozen predictions. No images or inference."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import j09_object_score as score


def lines(path, rows):
    path.write_bytes(b''.join((json.dumps(row)+'\n').encode() for row in rows))


class ObjectScore(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root/'release'
        self.labels, self.predictions = [], []
        episodes = []
        for eid, cls, category, n in [(20, 41, 'cup', 5), (10, 45, 'bowl', 3)]:
            video = f'{eid:064x}'
            episodes.append(dict(episode_id=eid, width=320, height=180, frames=n, fps=10, sha256=video,
                                 class_id=cls, category=category, video='private path'))
            for i in range(n):
                quality = 'Secondary' if (eid, i) == (10, 1) else 'Primary'
                self.labels.append(dict(episode_id=eid, frame_id=i, quality=quality, class_id=cls,
                                        category=category, box=[0, 0, 4, 4], phase='private task'))
                self.predictions.append(dict(video_sha256=video, frame_id=i, source='yolo', age_us=12, boxes=[]))
        (self.root/'meta.json').write_text(json.dumps(dict(episodes=episodes)))
        lines(self.root/'boxes.jsonl', self.labels)
        self.predictions[0]['boxes'] = [[39, 0, 0, 4, 4]]
        self.predictions[1].update(source='lk', age_us=33333, boxes=[
            [41, 0, 0, 1, 4], [41, 0, 0, 2, 4], [39, 0, 0, 4, 4]])
        self.predictions[2].update(source='template', age_us=33334, boxes=[[41, 0, 0, 3, 4]])
        self.predictions[3]['source'] = 'drop'
        self.predictions[6]['boxes'] = [[45, 0, 0, 4, 4]]
        self.arm = self.setup_run('L', self.predictions)

    def setup_run(self, name, rows, engine='e'*64):
        folder = self.root/name
        folder.mkdir(exist_ok=True)
        path = folder/'predictions.jsonl'
        lines(path, reversed(rows))
        meta = dict(predictions_sha256=score.sha(path.read_bytes()), engine_sha256=engine, path='private')
        (folder/'summary.json').write_text(json.dumps(meta))
        return name+'='+str(folder)

    def test_primary_iou_wait_streak_and_macro(self):
        result = score.run(self.root, [self.arm], self.out)
        self.assertEqual(score.verify(self.out), result)
        self.assertEqual((result['source']['frames'], result['source']['primary_frames']), (8, 7))
        metrics = result['runs']['L']
        cup = metrics['episodes']['20']
        exact = cup['same_class']
        self.assertEqual((exact['hits50'], exact['hits75'], exact['on_time_correct']), (2, 1, 1))
        self.assertEqual((exact['coverage50'], exact['coverage75'], exact['mean_best_iou']), (.4, .2, .25))
        self.assertEqual((exact['first_hit_wait_frames'], exact['longest_miss_frames']), (1, 2))
        any_class = cup['class_agnostic']
        self.assertEqual((any_class['hits50'], any_class['hits75'], any_class['first_hit_wait_frames']), (3, 3, 0))
        self.assertEqual(any_class['mean_best_iou'], .55)
        bowl = metrics['episodes']['10']['same_class']
        self.assertIsNone(bowl['first_hit_wait_frames'])
        self.assertEqual(bowl['longest_miss_frames'], 1)  # Unannotated middle frame breaks the streak.
        total, macro = metrics['total']['same_class'], metrics['macro']['same_class']
        self.assertEqual(total['longest_miss_frames'], 2)
        self.assertEqual((total['coverage50'], macro['coverage50']), (2/7, .2))
        self.assertEqual((macro['first_hit_wait_frames'], macro['episodes_without_hit']), (1, 1))
        self.assertEqual((total['mean_best_iou'], total['on_time_coverage']), (1.25/7, 1/7))
        self.assertEqual(metrics['total']['sources']['drop'], 1)

    def test_release_privacy_multiple_runs_and_no_hits(self):
        empty = self.setup_run('B0', [dict(r, boxes=[]) for r in self.predictions])
        result = score.run(self.root, [empty, self.arm], self.out)
        self.assertIsNone(result['runs']['B0']['macro']['same_class']['first_hit_wait_frames'])
        self.assertEqual(result['runs']['B0']['total']['same_class']['longest_miss_frames'], 5)
        self.assertEqual(score.verify(self.out), result)
        rows = list(csv.reader((self.out/'frames.csv').read_text().splitlines()))
        self.assertEqual(rows[0], ['run', 'episode_id', 'frame_id', 'source', 'age_us', 'best_iou', 'agnostic_iou'])
        self.assertEqual(len(rows), 15)
        for path in self.out.iterdir():
            for secret in ('private', 'cup', 'bowl', self.predictions[0]['video_sha256']):
                self.assertNotIn(secret, path.read_text())
        with self.assertRaises(FileExistsError):
            score.run(self.root, [self.arm], self.out)

    def test_invalid_predictions_and_hashes(self):
        p = self.predictions
        invalid = [p[:-1], p+[p[0]]]
        for delta in [dict(frame_id=True), dict(video_sha256='0'*64), dict(frame_id=5),
                      dict(source='other'), dict(source='drop'), dict(age_us=-1), dict(age_us=True),
                      dict(boxes=[[41, 0, 0, 321, 2]]), dict(boxes=[[41, 1, 0, 1, 2]]),
                      dict(boxes=[[41, 0, 0, float('nan'), 1]]), dict(boxes=[[False, 0, 0, 2, 2]])]:
            invalid.append([dict(p[0], **delta)]+p[1:])
        for i, rows in enumerate(invalid):
            with self.subTest(i=i), self.assertRaises(ValueError):
                score.run(self.root, [self.setup_run('bad', rows)], self.out)
        other = self.setup_run('T', p, 'a'*64)
        for runs in ([self.arm, other], [self.arm, self.arm], ['=private'], []):
            with self.assertRaises(ValueError):
                score.run(self.root, runs, self.out)
        (self.root/'L/predictions.jsonl').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'hash'):
            score.run(self.root, [self.arm], self.out)
        self.assertFalse(self.out.exists())

    def test_invalid_ground_truth_and_recalculation(self):
        f = self.root/'boxes.jsonl'
        for bad in (self.labels+[self.labels[0]], self.labels[:5],
                    [dict(self.labels[0], class_id=39)]+self.labels[1:]):
            lines(f, bad)
            with self.assertRaises(ValueError):
                score.run(self.root, [self.arm], self.out)
        lines(f, self.labels)
        result = score.run(self.root, [self.arm], self.out)
        result['runs']['L']['total']['same_class']['hits50'] += 1
        (self.out/'summary.json').write_text(json.dumps(result))
        with self.assertRaisesRegex(ValueError, 'metric mismatch'):
            score.verify(self.out)
        (self.out/'frames.csv').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'drift'):
            score.verify(self.out)


if __name__ == '__main__':
    unittest.main()
