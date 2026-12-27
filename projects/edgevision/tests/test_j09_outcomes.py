import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import j09_outcomes as tool


def write(path, rows):
    path.write_bytes(''.join(json.dumps(r)+'\n' for r in rows).encode())


class Outcomes(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.out, self.src = self.base/'export', self.base/'source.jsonl'
        self.rows = [dict(sample_id=f'private-id-{i}', task='private prompt', layout='six',
                          image_sha256=tool.flow.sha(bytes([i]))) for i in range(4)]
        blind = self.base/'blind'
        blind.mkdir()
        write(blind/'inputs.jsonl', self.rows)
        self.digest = tool.flow.sha((blind/'inputs.jsonl').read_bytes())
        self.labels = [dict(row, row=13-i, group=str(i//2), frames=6, indices=list(range(6)),
                            video_sha256=row['image_sha256'], reward=reward)
                       for i, (row, reward) in enumerate(zip(self.rows, [1, 2, 5, 3]))]
        write(self.src, self.labels)

    def arm(self, name, values):
        folder = self.base/name
        folder.mkdir()
        predictions, audit = [], []
        for row, guess, ms in zip(self.rows, values, (300, 301, 350, 351)):
            sid = row['sample_id']
            pred = guess or 'UNKNOWN'
            predictions.append(dict(sample_id=sid, prediction=pred))
            response = dict(text=str(pred), success=True, model='fixture', request_id=sid,
                            started_mono_ns=1, finished_mono_ns=1+ms*10**6)
            audit.append(dict(sample_id=sid, status='RATED' if guess else 'ABSTAIN', elapsed_ms=ms,
                              request_id=sid, image=row['image_sha256'], response=response,
                              request_sha256=tool.flow.sha(sid.encode())))
        write(folder/'predictions.jsonl', reversed(predictions))
        write(folder/'audit.jsonl', audit)
        meta = dict(samples=4, layout='six', model='fixture', inputs_sha256=self.digest, errors=0,
                    request_p50_ms=325.5, request_p95_ms=351, extra='private metadata')
        (folder/'run.json').write_text(json.dumps(meta))
        return f'{name}={folder}'

    def test_full_comparison_and_anonymous_rows(self):
        runs = [self.arm('B0', [1, None, 5, 1]), self.arm('B1', [None]*4),
                self.arm('B2', [2, 2, None, 5]), self.arm('O1', [None, 2, 5, 3]),
                self.arm('O2', [1, 2, 4, 3])]
        result = tool.run(self.src, runs, self.out)
        self.assertEqual(json.loads((self.out/'score.json').read_bytes()), tool.flow.compare(self.src, runs))
        self.assertEqual(json.loads((self.out/'summary.json').read_bytes()), result)
        self.assertEqual(set(result['paired']), {'B0', 'B2', 'O1'})
        self.assertEqual(result['common_answered'], 0)
        self.assertEqual(result['runs']['B0'], dict(answered=3, correct=2, tp=1, fp=0,
                         on_time_correct_300_ms=1, on_time_correct_350_ms=2, common_mae='NA'))
        self.assertEqual(result['runs']['B2']['fp'], 1)
        pair = result['paired']['B0']['B2']
        self.assertEqual((pair['common_answered'], pair['control_mae'], pair['candidate_mae']), (2, 1, 1.5))
        self.assertEqual((pair['all_wrong_to_correct'], pair['all_correct_to_wrong'],
                          pair['all_correctness_flips']), (1, 2, 3))
        self.assertEqual(result['paired']['O1']['B1']['all_correct_to_wrong'], 3)
        self.assertEqual(result['paired']['B2']['B1']['delta_mae'], 'NA')
        data = (self.out/'decisions.csv').read_bytes()
        self.assertEqual(tool.flow.sha(data), result['decisions_sha256'])
        rows = list(csv.reader(data.decode().splitlines()))
        self.assertEqual(rows[0], ['run', 'val_row', 'group', 'prediction', 'elapsed_ms'])
        self.assertEqual(len(rows), 21)
        self.assertEqual(rows[3], ['B0', '12', '0', 'UNKNOWN', '301'])
        for path in self.out.iterdir():
            self.assertNotIn(b'private', path.read_bytes())
        with self.assertRaises(FileExistsError):
            tool.run(self.src, runs, self.out)

    def test_subset_uses_first_control_and_shared_mae(self):
        runs = [self.arm('O2', [1, 2, 4, 3]), self.arm('B1', [None, 2, 5, 3])]
        result = tool.run(self.src, runs, self.out)
        self.assertEqual(result['control'], 'O2')
        self.assertEqual(result['common_answered'], 3)
        self.assertEqual(result['runs']['O2']['common_mae'], 1/3)
        self.assertEqual(result['paired']['O2']['B1']['all_correctness_flips'], 2)

    def test_reject_invalid_source_or_changed_results_before_export(self):
        runs = [self.arm('B0', [1]*4), self.arm('B2', [2]*4)]
        for change in (dict(row=12), dict(group='=private')):
            write(self.src, [dict(self.labels[0], **change)] + self.labels[1:])
            with self.assertRaises(ValueError):
                tool.run(self.src, runs, self.out)
        write(self.src, self.labels)
        report = tool.flow.compare(self.src, runs)
        (self.base/'B2/audit.jsonl').write_bytes(b'changed')
        with patch.object(tool.flow, 'compare', return_value=report), self.assertRaises(ValueError):
            tool.run(self.src, runs, self.out)
        self.assertFalse(self.out.exists())


if __name__ == '__main__':
    unittest.main()
