"""Anonymous validation pilot contract tests, using synthetic records."""
import json
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import j13_roboreward as rr
import j13_vlm as vlm
from j13_joint_review import compare


class Pilot(unittest.TestCase):
    def test_joint_shift_uses_fixed_anchors(self):
        action = list(range(40))
        result = compare(action, [0, 0]+action[:-2])
        self.assertEqual(result['anchors'], 24)
        self.assertEqual(result['best'], dict(shift=2, mae=0))
        self.assertEqual(result['same'], 2)
        self.assertEqual(compare([0]*40, [0]*40)['best']['shift'], 0)
        with self.assertRaises(ValueError):
            compare(action, action[:-1])
        with self.assertRaises(ValueError):
            compare(action, [float('nan')]*40)

    def test_sample_positions(self):
        self.assertEqual(rr.choose(120, 'six'), [0,24,48,71,95,119])
        self.assertEqual(rr.choose(13, 'last'), [12])
        self.assertEqual(rr.choose(13, 'repeat'), [12]*6)
        for count in (None, 3, 6.0, True):
            with self.assertRaises(ValueError):
                rr.choose(count, 'six')

    def test_version_and_source_group(self):
        root = 'droid/droid_originalsplit_train_index_44'
        raw = b'\n'.join(json.dumps(dict(file_name=root+x+'.mp4', task='Move it', reward=3)).encode()
                         for x in ('','_2','_attempt_1_score_3'))
        with self.assertRaises(ValueError):
            rr.samples(raw, [0])
        with patch.object(rr, 'META', rr.sha(raw)):
            rows = rr.samples(raw, [0,1,2])
            self.assertEqual({r['group'] for r in rows}, {'44'})
            self.assertEqual(len({r['sample_id'] for r in rows}), 3)
            for ids in ([0,0], [True], [-1], [3], []):
                with self.assertRaises(ValueError):
                    rr.samples(raw, ids)

    def test_unsafe_filename(self):
        raw = json.dumps(dict(file_name='../example.mp4',reward=1,task='test')).encode()
        with patch.object(rr, 'META', rr.sha(raw)), self.assertRaises(ValueError):
            rr.samples(raw, [0])

    def test_anonymous_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = json.dumps(dict(file_name='droid/droid_originalsplit_train_index_33_attempt_1_score_3.mp4',
                                  task='Put the cup in the bowl', reward=3, gpt5_mini_check='PRIVATE')).encode()
            (root/'rr-val.jsonl').write_bytes(raw)
            (root/'rr00000.mp4').write_bytes(b'fake')
            with patch.object(rr, 'META', rr.sha(raw)), patch.object(rr, 'render', return_value=(b'jpeg', {})):
                for condition in ('six','repeat'):
                    rr.prepare(root, root/condition, [0], condition)
            blind = root/'repeat/blind'
            row = json.loads((blind/'inputs.jsonl').read_text())
            self.assertEqual(row, json.loads((root/'six/blind/inputs.jsonl').read_text()))
            request = vlm.message(row, blind, 'xyz')
            self.assertIn('cup', request['messages'][1]['text'])
            for token in ('_score_','PRIVATE','reward','file_name'):
                self.assertNotIn(token, json.dumps(request))
            for key in ('reward','gpt5_mini_check','file_name','group'):
                with self.assertRaises(ValueError):
                    vlm.validate(dict(row, **{key: 'secret'}))
            (blind/(row['image_sha256']+'.jpg')).write_bytes(b'changed')
            with self.assertRaises(ValueError):
                vlm.message(row, blind, 'xyz')


if __name__ == '__main__':
    unittest.main()
