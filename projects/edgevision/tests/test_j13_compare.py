"""Synthetic DROID comparisons. No model, network, or actual episodes required."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import j13_compare as tool


# ID, group, task, video key, displayed frames, reward, last, six.
SAMPLES = [('a', 'A', 'pack', 'short', 10, 1, 5, 1),
           ('b', 'A', 'pack', 'mid', 20, 3, 3, 'ABSTAIN'),
           ('c', 'A', 'pack', 'long', 30, 5, 3, 5),
           ('d', 'A', 'move', 'long', 30, 1, 3, 1),
           ('e', 'B', 'pack', 'other', 40, 5, 'ERROR', 5)]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, rows):
    path.write_bytes(''.join(json.dumps(r) + '\n' for r in rows).encode())


def fixture(root, layout, samples=SAMPLES):
    (root / 'blind').mkdir(parents=True)
    (root / 'jetson').mkdir()
    src, ref, inputs, pred, audit = [], [], [], [], []
    for sid, group, task, key, frames, reward, last, six in samples:
        answer = last if layout == 'last' else six
        status = 'RATED' if type(answer) is int else answer
        value = answer if status == 'RATED' else 'UNKNOWN'
        image = sha((layout + key).encode())
        indices = [frames-1] if layout == 'last' else [round(i*(frames-1)/5) for i in range(6)]
        src.append(dict(sample_id=sid, group=group, task=task, frames=frames, reward=reward, indices=indices,
                        video_sha256=sha(key.encode()), image_sha256=image, row=ord(sid)))
        ref.append(dict(sample_id=sid, reward=reward))
        inputs.append(dict(sample_id=sid, task=task, layout=layout, image_sha256=image))
        pred.append(dict(sample_id=sid, prediction=value))
        audit.append(dict(sample_id=sid, status=status, image=image))
    write(root / 'source.jsonl', src)
    write(root / 'reference.jsonl', ref)
    write(root / 'blind/inputs.jsonl', inputs)
    write(root / 'jetson/predictions.jsonl', reversed(pred))
    write(root / 'jetson/audit.jsonl', audit)
    meta = dict(layout=layout, model='fixture', samples=len(src),
                inputs_sha256=sha((root / 'blind/inputs.jsonl').read_bytes()))
    (root / 'jetson/run.json').write_text(json.dumps(meta))


class CompareTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.last, self.six = self.root / 'last', self.root / 'six'
        fixture(self.last, 'last')
        fixture(self.six, 'six', SAMPLES[::-1])

    def test_full_equal_groups_and_common_answered(self):
        report = tool.compare(self.last, self.six)
        self.assertEqual((report['total'], report['groups'], report['videos']), (5, 2, 4))
        last, six = report['last'], report['six']
        self.assertEqual((last['model_abstentions'], last['runtime_errors']), (0, 1))
        self.assertEqual((six['model_abstentions'], six['runtime_errors']), (1, 0))
        self.assertEqual((last['predicted_fives'], last['false_fives'], last['reference_below_five']), (1, 1, 3))
        self.assertEqual((last['overall_accuracy'], last['answered_mae'], last['false_five_rate']), (.2, 2, 1/3))
        self.assertEqual(six['false_fives'], 0)
        macro = report['equal_group']
        self.assertEqual((macro['last']['answered_groups'], macro['last']['answered_mae']), (1, 2))
        self.assertEqual((macro['last']['coverage'], macro['last']['overall_accuracy']), (.5, .125))
        self.assertEqual((macro['six']['coverage'], macro['six']['overall_accuracy']), (.875, .875))
        common = report['common']
        self.assertEqual((common['total'], common['groups']), (3, 1))
        self.assertEqual((common['six_better'], common['tied'], common['six_worse']), (3, 0, 0))
        self.assertEqual((common['last']['answered_mae'], common['six']['answered_mae']), (8/3, 0))

    def test_pair_types_and_shared_denominators(self):
        pairs = tool.compare(self.last, self.six)['pairs']
        instruction, progress = pairs['instruction'], pairs['progress']
        self.assertEqual((instruction['eligible'], instruction['last']['ties'], instruction['six']['correct']),
                         (1, 1, 1))
        self.assertEqual(instruction['last']['accuracy'], 0)
        self.assertEqual((progress['groups'], progress['eligible'], progress['last']['answered']), (1, 3, 3))
        self.assertEqual((progress['last']['reversed'], progress['last']['ties']), (2, 1))
        self.assertEqual((progress['six']['unanswered'], progress['six']['correct']), (2, 1))
        self.assertEqual(progress['common']['last']['answered'], 1)
        self.assertEqual(progress['common']['six']['answered'], 1)

    def test_equal_truth_same_length_and_different_sources_do_not_form_progress_pairs(self):
        a = dict(group='A', task='pack', video_sha256='v', frames=30, reward=2, last=1, six=2)
        for b in [dict(a, frames=40), dict(a, reward=3), dict(a, group='B', frames=40, reward=4)]:
            self.assertEqual(tool.pair_report([a, b], False)['eligible'], 0)
        self.assertEqual(tool.pair_report([a, dict(a, task='other')], True)['eligible'], 0)
        # Longer clip has a lower reference score. Correctness follows the rating direction.
        b = dict(a, frames=50, reward=1, last=2, six=1)
        p = tool.pair_report([a, b], False)
        self.assertEqual((p['last']['reversed'], p['six']['correct']), (1, 1))

    def test_no_common_answers_or_pairs(self):
        rows = [('a', 'A', 'pack', 'short', 10, 1, 'ERROR', 'ABSTAIN')]
        for layout in tool.VIEWS:
            fixture(self.root / ('none-' + layout), layout, rows)
        report = tool.compare(self.root / 'none-last', self.root / 'none-six')
        self.assertEqual(report['common']['total'], 0)
        self.assertEqual(report['common']['last']['answered_mae'], 'NA')
        self.assertEqual(report['equal_group']['last']['answered_accuracy'], 'NA')
        self.assertEqual(report['pairs']['instruction']['six']['accuracy'], 'NA')

    def test_missing_duplicate_or_inconsistent_bindings(self):
        for name, change in [
            ('source.jsonl', lambda rows: rows.pop()),
            ('reference.jsonl', lambda rows: rows.append(rows[0])),
            ('reference.jsonl', lambda rows: rows[0].update(reward=True)),
            ('source.jsonl', lambda rows: rows[0].update(video_sha256='0'*64)),
            ('source.jsonl', lambda rows: rows[0].update(group='changed')),
            ('source.jsonl', lambda rows: rows[0].update(indices=[39]*6)),
            ('blind/inputs.jsonl', lambda rows: rows[0].update(task='wrong')),
            ('jetson/predictions.jsonl', lambda rows: rows[0].update(sample_id='extra')),
            ('jetson/audit.jsonl', lambda rows: rows[0].update(status='ABSTAIN')),
            ('jetson/audit.jsonl', lambda rows: rows[0].update(image='0'*64)),
            ('jetson/audit.jsonl', lambda rows: rows[0].update(response={'success': True, 'text': '3'})),
        ]:
            path = self.six / name
            raw = path.read_bytes()
            with self.subTest(file=name):
                records = [json.loads(line) for line in raw.splitlines()]
                change(records)
                write(path, records)
                with self.assertRaises(ValueError):
                    tool.compare(self.last, self.six)
                path.write_bytes(raw)

    def test_cross_layout_ids_and_model_mismatch(self):
        fixture(self.root / 'short', 'six', SAMPLES[:3])
        with self.assertRaisesRegex(ValueError, 'layout ID'):
            tool.compare(self.last, self.root / 'short')
        path = self.six / 'jetson/run.json'
        path.write_text(json.dumps(dict(json.loads(path.read_bytes()), model='different')))
        with self.assertRaisesRegex(ValueError, 'model'):
            tool.compare(self.last, self.six)

    def test_available_media_and_exclusive_output(self):
        video = self.root / 'rr00097.mp4'
        video.write_bytes(b'short')
        out = self.root / 'result.json'
        report = tool.run(self.last, self.six, out)
        self.assertEqual(report, json.loads(out.read_bytes()))
        self.assertEqual(report['media_rows_verified']['last']['videos'], 1)
        with self.assertRaises(FileExistsError):
            tool.run(self.last, self.six, out)
        video.write_bytes(b'edited')
        with self.assertRaisesRegex(ValueError, 'changed videos'):
            tool.compare(self.last, self.six)


if __name__ == '__main__':
    unittest.main()
