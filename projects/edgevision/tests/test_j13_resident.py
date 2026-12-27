"""Pure protocol and extraction regression checks, without running a model or using real media."""
import io
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import j13_resident as native
import j13_roboreward as rr
from j13_sensitivity import summarize


class Resident(unittest.TestCase):
    def setUp(self):
        self.ready = dict(schema_version=1,model=native.bridge.MODEL,warmup_ok=True)
        self.entries = [(dict(sample_id=str(i),image_sha256='f'*64),b'wire',f'r{i}') for i in range(2)]
        self.replies = [dict(schema_version=1,model=native.bridge.MODEL,request_id=f'r{i}',
                             success=True,finish_reason='end-of-sequence',generated_tokens=2,
                             text=t,started_mono_ns=20+10*i,finished_mono_ns=29+10*i)
                        for i,t in enumerate(['[2]', 'UNKNOWN'])]

    def parse(self):
        return list(native.answers(self.ready,self.replies,self.entries,10,40))

    def test_wire(self):
        header = native.READY+b' '+json.dumps(self.ready).encode()+b'\n'
        lines = [native.RESULT+b' '+json.dumps(r).encode()+b'\n' for r in self.replies]
        self.assertEqual(native.protocol(io.BytesIO(b'noise\n'+header+b''.join(lines)),2),
                         (self.ready, self.replies))
        for bad in [header+lines[0],header+header+b''.join(lines),b''.join(lines)+header,
                    header+b''.join(lines)+lines[0]]:
            with self.assertRaises(ValueError):
                native.protocol(io.BytesIO(bad),2)

    def test_unknown_and_unparseable_are_distinct(self):
        first, second = self.parse()
        self.assertEqual(first[1]['prediction'],2)
        self.assertEqual(second[0]['status'],'ABSTAIN')
        self.replies[0]['text']='[true]'
        first = self.parse()[0]
        self.assertEqual((first[0]['status'],first[1]['prediction']),('ERROR','UNKNOWN'))

    def test_identity_time_and_transport(self):
        original = self.replies[1]
        for delta in (dict(request_id='r0'),dict(started_mono_ns=25),dict(finished_mono_ns=41),
                      dict(success=False),dict(model='other')):
            self.replies[1] = dict(original,**delta)
            with self.assertRaises(ValueError):
                self.parse()

    def test_tail_grid_exception(self):
        self.assertEqual(rr.time_step(12,13,13,14,True),1)
        self.assertEqual(rr.time_step(12,12,13,14,True),0)
        for args in ((12,13,13,14,False),(12,13,13,13,True),(4,5,13,14,True),(12,14,13,14,True)):
            with self.assertRaises(ValueError):
                rr.time_step(*args)

    def test_constant_uses_same_denominator(self):
        values = []
        for i, (last, six) in enumerate([(4, 5), (1, 'UNKNOWN')]):
            values.append(dict(group='example', sample_id=str(i), reward=5, last=last, six=six,
                               last_status='RATED', six_status='ABSTAIN' if i else 'RATED',
                               constant3=3, constant3_status='RATED'))
        stats = summarize(values, ['last','six'])
        self.assertEqual(stats['shared'],1)
        self.assertEqual(stats['paired']['constant3']['answered'],1)
        self.assertEqual(stats['all']['constant3']['answered'],2)
        self.assertEqual(stats['paired']['six']['true_fives'],1)


if __name__=='__main__':
    unittest.main()
