"""Test HTML packaging with synthetic, unordered manifests. No model or data downloads."""
import base64
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import j13_explorer as explorer


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def prepare(root, view, n):
    (root / 'blind').mkdir(parents=True)
    (root / 'jetson').mkdir()
    records, inputs, refs, preds, audit = [], [], [], [], []
    for i in range(n):
        sid = f'{i:016x}'
        key = str(i // 3)
        # Byte fixtures only. Actual displayed images are checked separately on the development pilot.
        raw = b'\xff\xd8\xff' + (view + key).encode() + b'\xff\xd9'
        image = sha(raw)
        (root / 'blind' / (image + '.jpg')).write_bytes(raw)
        task = 'test </script><script>bad()</script>' if not i else f'goal {i}'
        inputs.append(dict(sample_id=sid, task=task, layout=view, image_sha256=image))
        refs.append(dict(sample_id=sid, reward=i % 5 + 1))
        records.append(dict(sample_id=sid, group=key, task=task, reward=i % 5 + 1, row=i,
                            video_sha256=sha(key.encode()), image_sha256=image, frames=6,
                            indices=[5] if view == 'last' else list(range(6))))
        status = ('ABSTAIN' if view == 'last' else 'ERROR') if not i else 'RATED'
        preds.append(dict(sample_id=sid, prediction='UNKNOWN' if not i else (i + 1) % 5 + 1))
        audit.append(dict(sample_id=sid, image=image, status=status))
    for file, lines in [('source.jsonl', records), ('blind/inputs.jsonl', inputs),
                        ('reference.jsonl', refs), ('jetson/predictions.jsonl', preds[::-1]),
                        ('jetson/audit.jsonl', audit)]:
        (root / file).write_bytes(''.join(json.dumps(row) + '\n' for row in lines).encode())
    run = dict(model='synthetic', layout=view, samples=n, inputs_sha256=sha((root / 'blind/inputs.jsonl').read_bytes()))
    (root / 'jetson/run.json').write_bytes(json.dumps(run).encode())


class ExplorerTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.last, self.six = self.base / 'last', self.base / 'six'
        self.out = self.base / 'report.html'

    def make_runs(self, count=3):
        for view in ('last', 'six'):
            prepare(self.base / view, view, count)

    def test_pack(self):
        self.make_runs(120)
        report = explorer.build(self.last, self.six, self.out)
        self.assertEqual((report['samples'], report['distinct_images']), (120, 80))
        page = self.out.read_text(encoding='utf-8')
        payload = json.loads(re.search(r'id="data">(.*?)</script>', page)[1])
        self.assertEqual(payload['records'][0]['last']['status'], 'ABSTAIN')
        self.assertEqual(payload['records'][0]['six']['status'], 'ERROR')
        self.assertEqual(payload['records'][1]['six']['prediction'], 3)
        self.assertNotIn('<script>bad()', page)
        self.assertIn('<script>bad()', payload['records'][0]['task'])
        self.assertNotIn('video/mp4', page)
        digest = base64.b64encode(hashlib.sha256(explorer.JS.encode()).digest()).decode()
        self.assertIn('sha256-' + digest, page)
        for digest, data in payload['images'].items():
            self.assertEqual(sha(base64.b64decode(data)), digest)

    def test_missing_or_changed_jpeg(self):
        self.make_runs()
        image = next((self.last / 'blind').glob('*.jpg'))
        image.unlink()
        with self.assertRaises(ValueError):
            explorer.build(self.last, self.six, self.out)
        image.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            explorer.build(self.last, self.six, self.out)
        self.assertFalse(self.out.exists())

    def test_reject_cross_layout_mismatch(self):
        self.make_runs()
        path = self.six / 'source.jsonl'
        raw = path.read_bytes()
        path.write_bytes(raw.replace(b'"group": "0"', b'"group": "1"'))
        with self.assertRaisesRegex(ValueError, 'group'):
            explorer.build(self.last, self.six, self.out)
        self.assertFalse(self.out.exists())

    def test_refuse_overwrite(self):
        self.make_runs()
        self.out.write_bytes(b'prior')
        with self.assertRaises(FileExistsError):
            explorer.build(self.last, self.six, self.out)
        self.assertEqual(self.out.read_bytes(), b'prior')


if __name__ == '__main__':
    unittest.main()
