"""Offline integrity and grouped scoring checks. No media or inference required."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import j11_host as host


class Host(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_cache_refuses_overwrite_even_with_fetch(self):
        data = b'0000ftypdemo'
        digest = host.sha(data)
        item = ('droid/droid_originalsplit_train_index_13.mp4', digest, len(data))
        with patch.object(host, 'download', return_value=data) as mock:
            with self.assertRaises(ValueError):
                host.video(self.root, item, False)
            self.assertEqual(host.video(self.root, item, True), len(data))
            self.assertEqual(host.video(self.root, item, True), len(data))
            cached = self.root/(digest+'.mp4')
            cached.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                host.video(self.root, item, True)
            self.assertEqual(cached.read_bytes(), b'corrupt')
            mock.assert_called_once()

    def test_missing_or_extraneous_blind_files_fail_closed(self):
        blind = self.root/'blind'
        blind.mkdir()
        prompts, labels, records = [], [], []
        for i in range(77):
            data = str(i).encode()
            digest = host.sha(data)
            row = dict(sample_id=f'{i:016x}', task='pick', image_sha256=digest)
            prompts.append(dict(row, layout='six'))
            labels.append(dict(sample_id=row['sample_id'], reward=2))
            records.append(dict(row, row=i, group='g', video_sha256=digest, frames=6,
                                indices=list(range(6)), reward=2, penultimate_gap=False))
            (blind/(digest+'.jpg')).write_bytes(data)
        host.rr.rows(blind/'inputs.jsonl', prompts)
        host.rr.rows(self.root/'reference.jsonl', labels)
        host.rr.rows(self.root/'source.jsonl', records)
        with patch.object(host, 'EPISODES', host.episodes(records)):
            self.assertEqual(host.verify(self.root)[2]['verified_jpegs'], 77)
            extra = blind/'label.jsonl'
            extra.write_text('leaked')
            with self.assertRaisesRegex(ValueError, 'unexpected files'):
                host.verify(self.root)
            extra.unlink()
            (blind/(digest+'.jpg')).unlink()
            with self.assertRaisesRegex(ValueError, 'missing image'):
                host.verify(self.root)

    def test_episode_signature_binds_nonjpeg_fields(self):
        rows = [dict(row=i, group='a', task='task', pts_s=[0.1,0.2], image_sha256='a') for i in [0,1]]
        sig = host.episodes(rows)
        self.assertEqual(sig, host.episodes([dict(r, image_sha256='b') for r in reversed(rows)]))
        for field, value in [('group','b'), ('pts_s',[0.1,0.3]), ('task','other')]:
            self.assertNotEqual(sig, host.episodes([rows[0],dict(rows[1], **{field:value})]))

    def test_paired_abstentions_and_group_weights(self):
        rows = {i:dict(group=g, reference=5, six=3, host=x) for i,(g,x) in enumerate(
            [('a',5), ('b',1), ('b',1), ('c','UNKNOWN')])}
        stats = host.common(rows, 'six', 'host')
        self.assertEqual((stats['answered'],stats['groups'],stats['new_unknown']), (3,2,1))
        self.assertAlmostEqual(stats['after']['mae'], 8/3)
        self.assertEqual(stats['after']['equal_group_mae'], 2)
        self.assertEqual(host.common({0:rows[3]}, 'six', 'host')['after']['mae'], 'NA')

    def test_same_video_requires_same_jpeg(self):
        a = dict(video_sha256='a', image_sha256='x')
        host.check_images([a, a])
        for other in [dict(a,image_sha256='y'), dict(a,video_sha256='b')]:
            with self.assertRaises(ValueError):
                host.check_images([a, other])

    def write_run(self, rows, inputs, patch_meta=None):
        def write(name, data):
            path = self.root/name
            path.write_text(''.join(json.dumps(r)+'\n' for r in data), encoding='utf8')
            return host.sha(path.read_bytes())

        pred = [dict(sample_id=k, prediction=p) for k,p,_,_,_ in rows]
        details = [dict(sample_id=k, state=s, raw=t, eos=e) for k,_,s,t,e in reversed(rows)]
        meta = dict(samples=len(rows), inputs_sha256=inputs,
                    predictions_sha256=write('predictions.jsonl', pred),
                    audit_sha256=write('audit.jsonl', details),
                    invalid=sum(r['state']=='invalid' for r in details),
                    abstain=sum(r['state']=='abstain' for r in details))
        meta.update(patch_meta or {})
        (self.root/'run.json').write_text(json.dumps(meta), encoding='utf8')

    def test_j10_alignment_and_eos(self):
        rows = [('a',5,'rated',' 5\n',True), ('b','UNKNOWN','abstain','UNKNOWN',True),
                ('c','UNKNOWN','invalid','5',False), ('d','UNKNOWN','invalid','bad',True)]
        inputs = host.sha(b'blind')
        index = dict.fromkeys('abcd')
        self.write_run(rows, inputs)
        guesses, stats = host.load_run(self.root, index, inputs)
        self.assertEqual(guesses, dict(a=5,b='UNKNOWN',c='UNKNOWN',d='UNKNOWN'))
        self.assertEqual((stats['rated'],stats['invalid'],stats['abstain']), (1,2,1))
        for key, value in [('samples',3), ('samples',4.0), ('inputs_sha256','other'),
                           ('predictions_sha256','other'), ('audit_sha256','other'),
                           ('abstain', True), ('invalid',1)]:
            with self.subTest(meta=key):
                self.write_run(rows, inputs, {key:value})
                with self.assertRaises(ValueError):
                    host.load_run(self.root, index, inputs)
        for first in [('z',5,'rated','5',True), ('b',5,'rated','5',True), ('a',5,'rated','5',False),
                      ('a',5,'rated','5',1), ('a',5,'other','5',True), ('a',5,'rated','4',True),
                      ('a',True,'rated','1',True), ('a','UNKNOWN','abstain','UNKNOWN',False)]:
            with self.subTest(first=first):
                self.write_run([first]+rows[1:], inputs)
                with self.assertRaises(ValueError):
                    host.load_run(self.root, index, inputs)

    def test_fixed_set_scoring_is_id_joined(self):
        rows, _, _ = host.audit.load(host.HISTORY)
        ids = {str(i):i for i in rows}
        inputs = host.sha(b'blind')
        cases = [(k, rows[i]['six']) for k,i in reversed(ids.items())]
        self.write_run([(k,p,'abstain' if p=='UNKNOWN' else 'rated',str(p),True) for k,p in cases], inputs)
        with patch.object(host, 'verify', return_value=(rows, ids, dict(inputs_sha256=inputs))):
            stats = host.score(self.root, self.root, self.root)
            self.assertEqual(stats['methods']['host'], stats['methods']['six'])
            self.assertEqual(stats['paired']['host_control']['corrected'], 0)
            candidate = stats['methods']['host']
            self.assertEqual((candidate['tp'],candidate['fp'],candidate['answered']), (0,0,107))
            self.assertEqual(candidate['changed_instruction']['pairs'], 43)
            self.assertEqual(candidate['shorter_clip']['pairs'], 34)
            self.assertEqual(candidate['both_eligible'], 19)


if __name__ == '__main__':
    unittest.main()
