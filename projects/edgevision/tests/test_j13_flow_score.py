"""Synthetic resident logs for multi-arm J13 comparisons."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import j13_flow_score as tool


def write(path, rows):
    path.write_bytes(''.join(json.dumps(row)+'\n' for row in rows).encode())


class FlowScores(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / 'source.jsonl'
        self.out = self.root / 'summary.json'
        self.rows = [dict(sample_id='private-id-'+str(i), task='private text',
                          image_sha256=tool.sha(bytes([i])), layout='six') for i in range(5)]
        write(self.source, [dict(row, reward=i+1, frames=6, indices=list(range(6)),
                                 video_sha256=row['image_sha256']) for i, row in enumerate(self.rows)])
        (self.root/'blind').mkdir()
        self.inputs = self.root/'blind/inputs.jsonl'
        write(self.inputs, self.rows)
        self.runs = [self.fixture('control', [1, 5, 'ABSTAIN', 4, 4]),
                     self.fixture('variant', [5, 2, 2, 'ERROR', 5])]

    def fixture(self, name, values):
        directory = self.root/name
        directory.mkdir()
        predictions, audit = [], []
        for i, (row, value) in enumerate(zip(self.rows, values), 1):
            status = 'RATED' if type(value) is int else value
            pred = value if status == 'RATED' else 'UNKNOWN'
            sid = row['sample_id']
            predictions.append(dict(sample_id=sid, prediction=pred))
            response = dict(request_id=sid, model='model', success=True, started_mono_ns=1,
                            finished_mono_ns=1+i*1000000, text=str(pred) if status != 'ERROR' else '?')
            audit.append(dict(sample_id=sid, image=row['image_sha256'], elapsed_ms=i, status=status,
                              response=response, request_id=sid, request_sha256=tool.sha(sid.encode())))
            if status == 'ERROR':
                audit[-1]['error'] = 'INVALID_SELECTION'
        write(directory/'predictions.jsonl', reversed(predictions))
        write(directory/'audit.jsonl', audit)
        run = dict(samples=5, layout='six', inputs_sha256=tool.sha(self.inputs.read_bytes()),
                   model='model', errors=values.count('ERROR'), request_p50_ms=3, request_p95_ms=5,
                   new_field='private data')
        (directory/'run.json').write_text(json.dumps(run))
        return name+'='+str(directory)

    def test_five_arms_and_private_output(self):
        runs = self.runs + [self.fixture('v'+str(i), [i]*5) for i in range(1, 4)]
        report = tool.run(self.source, runs, self.out)
        self.assertEqual(json.loads(self.out.read_text()), report)
        self.assertNotIn('private', self.out.read_text())
        self.assertEqual(len(report['paired']), 4)
        a, b = report['runs']['control'], report['runs']['variant']
        self.assertEqual((a['coverage'], a['correct'], a['answered_mae']), (0.8, 2, 1))
        self.assertEqual((b['tp'], b['fp'], b['runtime_errors'], a['model_abstentions']), (1, 1, 1, 1))
        p = report['paired']['variant']
        self.assertEqual((p['common_answered'], p['control_mae'], p['candidate_mae']), (3, 4/3, 4/3))
        self.assertEqual((p['better'], p['worse'], p['prediction_flips']), (2, 1, 3))
        self.assertEqual((p['wrong_to_correct'], p['correct_to_wrong']), (2, 1))
        self.assertEqual((p['completion_gained'], p['completion_lost']), (2, 1))
        self.assertEqual((p['answer_gained'], p['answer_lost']), (1, 1))
        with self.assertRaises(FileExistsError):
            tool.run(self.source, runs, self.out)

    def test_no_common_and_no_blind_file(self):
        abstain = self.fixture('abstain', ['ABSTAIN']*5)
        self.inputs.unlink()
        report = tool.compare(self.source, self.runs + [abstain])
        self.assertEqual(report['paired']['abstain']['delta_mae'], 'NA')
        self.assertEqual(report['runs']['abstain']['coverage'], 0)

    def test_mismatches(self):
        file = self.root/'variant/audit.jsonl'
        audit = list(tool.records(file.read_bytes()).values())
        for key, value in [('sample_id', 'unexpected'), ('sample_id', audit[1]['sample_id']),
                           ('image', '0'*64), ('elapsed_ms', 3), ('status', 'ABSTAIN')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                write(file, [dict(audit[0], **{key: value})]+audit[1:])
                tool.run(self.source, self.runs, self.out)
        write(file, audit[:-1])
        with self.assertRaises(ValueError):
            tool.run(self.source, self.runs, self.out)
        self.assertFalse(self.out.exists())

    def test_labels_and_hash(self):
        for runs in (self.runs[:1], self.runs[:1]*2, [self.runs[0], 'bad/path=folder']):
            with self.assertRaises(ValueError):
                tool.compare(self.source, runs)
        self.inputs.write_bytes(self.inputs.read_bytes().replace(b': ', b':'))
        with self.assertRaises(ValueError):
            tool.compare(self.source, self.runs)


if __name__ == '__main__':
    unittest.main()
