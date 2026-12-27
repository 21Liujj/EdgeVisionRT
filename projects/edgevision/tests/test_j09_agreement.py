import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import j09_agreement as tool
from j09_task_replay import emit
from j13_flow import digest, index


class Agreement(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root/'report'
        self.ref, self.arm = self.root/'B0', self.root/'B1'
        self.mapping = [dict(sample_id=c*16, image_sha256=c*64, video_sha256=c*64,
                             frames=6, indices=list(range(6)), penultimate_gap=c == 'b') for c in 'ab']
        videos, _ = index(self.mapping)
        cup = (41, [0, 0, 3, 2])
        cup2 = (41, [8, 0, 11, 2])
        bottle = (39, [0, 0, 3, 2])
        bottle2 = (39, [8, 0, 11, 2])
        shifted = (39, [1, 0, 4, 2])  # IoU exactly 0.5
        person = (0, [8, 3, 19, 8])
        reference = [[cup], [cup, bottle, bottle2, person], [], [cup, cup2], [cup, bottle], []]
        observed = [[cup], [cup, shifted, shifted, person], [cup], [], [cup, bottle], []]
        for folder, frames in [(self.ref, reference), (self.arm, observed)]:
            folder.mkdir()
            results = {('a'*64, i): ('track' if folder == self.arm and 1 <= i <= 3 else 'detect', boxes)
                       for i, boxes in enumerate(frames)}
            results.update({('b'*64, i): ('detect', [bottle] if i == 0 else []) for i in range(6)})
            report = emit(results, videos, folder/'tracks.jsonl')
            (folder/'mapping.json').write_text(json.dumps(self.mapping))
            report.update(videos=2, tasks=2, mapping_sha256=digest(folder/'mapping.json'), engine_sha256='e'*64)
            (folder/'summary.json').write_text(json.dumps(report))

    def compare(self):
        return tool.run(self.ref, [f'B1={self.arm}', f'O1={self.ref}'], self.out)

    def test_greedy_counts_onsets_and_anonymous_output(self):
        report = self.compare()
        self.assertEqual(json.loads((self.out/'summary.json').read_bytes()), report)
        for scope, expected in {'all': (12, 10, 9, 7), 'cup_bottle': (12, 9, 8, 6),
                                'skipped_cup_bottle': (3, 5, 4, 2), 'onset_cup_bottle': (3, 5, 3, 2),
                                'skipped_onset_cup_bottle': (2, 4, 2, 1)}.items():
            item = report['runs']['B1'][scope]
            self.assertEqual(tuple(item[k] for k in tool.FIELDS), expected)
            self.assertEqual(item['matched_over_reference'], expected[3]/expected[1])
            self.assertEqual(item['matched_over_predicted'], expected[3]/expected[2])
        self.assertIsNone(report['runs']['O1']['skipped_cup_bottle']['matched_over_reference'])
        csv_text = (self.out/'clips.csv').read_text()
        for secret in ('a'*64, 'b'*64, str(self.root), 'score', 'image'):
            self.assertNotIn(secret, csv_text)
        rows = list(csv.DictReader(csv_text.splitlines()))
        self.assertEqual(len(rows), 2*2*len(tool.SCOPES))
        self.assertTrue(all(r['frames'] == '0' for r in rows if r['clip'] == '1' and 'onset' in r['scope']))
        with self.assertRaises(FileExistsError):
            self.compare()

    def test_empty_prediction_preserves_reference_and_class_mismatch(self):
        stats = {k: tool.Counter() for k in tool.SCOPES}
        cup = (41, [0, 0, 4, 4])
        tool.update(stats, [cup], [], True, {41})
        item = tool.rates(stats['onset_cup_bottle'])
        self.assertEqual(item['matched_over_reference'], 0)
        self.assertIsNone(item['matched_over_predicted'])
        tool.update(stats, [cup], [(39, cup[1])], False, set())
        self.assertEqual(stats['all']['matched'], 0)

    def test_identity_and_hash_failures(self):
        path = self.arm/'summary.json'
        original = json.loads(path.read_bytes())
        for key in ('tracks_sha256', 'engine_sha256', 'mapping_sha256'):
            path.write_text(json.dumps(dict(original, **{key: 'f'*64})))
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.compare()
        path.write_text(json.dumps(original))
        (self.arm/'mapping.json').write_bytes(b'[]')
        with self.assertRaises(ValueError):
            self.compare()
        self.assertFalse(self.out.exists())

    def test_reject_frame_gaps_duplicates_and_bad_boxes_even_with_new_hash(self):
        path, meta = self.ref/'tracks.jsonl', self.ref/'summary.json'
        data = [json.loads(line) for line in path.read_bytes().splitlines()]
        first = data[0]
        track = first['tracks'][0]
        variants = [data[:-1], data[1:], data+[first], [first]+data,
                    data[:-1]+[dict(data[-1], t_ns=500000000)]]
        for change in [dict(source='lk'), dict(source='unknown'), dict(generation=True), dict(frame_id=1),
                       dict(session='b'*64), dict(tracks=[track, track]),
                       dict(tracks=[dict(track, box=[2, 0, 1, 1])])]:
            variants.append([dict(first, **change)]+data[1:])
        for i, rows in enumerate(variants):
            path.write_bytes(b''.join((json.dumps(r)+'\n').encode() for r in rows))
            meta.write_text(json.dumps(dict(json.loads(meta.read_bytes()), tracks_sha256=digest(path))))
            with self.subTest(i=i), self.assertRaises(ValueError):
                self.compare()
        self.assertFalse(self.out.exists())


if __name__ == '__main__':
    unittest.main()
