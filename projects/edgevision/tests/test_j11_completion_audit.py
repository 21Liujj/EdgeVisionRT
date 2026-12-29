"""Offline completion diagnostics, including ambiguous videos and abstentions."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import j11_completion_audit as audit


def item(group, video, frames, reference, six, last=3):
    return dict(group=group, video=video, frames=frames, reference=reference, six=six, last=last)


class CompletionAudit(unittest.TestCase):
    def setUp(self):
        self.rows = {
            0:item('a','x',10,5,4), 1:item('a','x',10,1,3), 2:item('a','x',10,3,4),
            3:item('a','y',5,2,1), 4:item('a','z',6,4,'UNKNOWN'),
            5:item('b','u',20,5,3), 6:item('b','v',10,2,5),
        }
        self.classes = [[0,3,4],[5,6]]

    def test_only_other_instructions_and_strictly_shorter_same_task(self):
        pos, neg, changed, shorter = audit.contrasts(self.rows, self.classes)
        self.assertEqual((pos, neg), ([0,5],[1,2,3,4,6]))
        self.assertEqual(changed, {0:[1,2],5:[]})
        self.assertEqual(shorter, {0:[3,4],5:[6]})
        self.rows[6]['frames'] = 21
        self.assertEqual(audit.contrasts(self.rows, self.classes)[3][5], [])

    def test_nonidentifiable_inputs_count_rows_not_cross_product(self):
        self.rows[7] = item('a','x',10,5,4)
        r = audit.summarize(self.rows, self.classes, ('six',))
        self.assertEqual(r['video_only'], dict(max_tp_if_zero_fp=1, min_fp_if_all_tp=2))
        self.assertEqual(r['methods']['six']['same_video']['pairs'], 4)
        self.assertEqual(r['methods']['six']['grade_only']['max_tp_if_zero_fp'], 0)
        self.assertEqual(r['methods']['six']['fp_rows'], [6])

    def test_empty_group_tie_or_refusal_cannot_win(self):
        r = audit.summarize(self.rows, self.classes, ('last','six'))
        six = r['methods']['six']
        self.assertEqual(six['same_video']['strictly_higher_rows'], [])
        self.assertEqual(six['same_instruction_shorter']['strictly_higher_rows'], [])
        self.assertEqual(six['same_instruction_shorter']['unanswered'], 1)
        self.assertEqual(r['paired_ordering']['last_to_six']['same_instruction_shorter']['common_answered'], 2)
        self.rows[2]['six'] = self.rows[4]['six'] = 1
        self.assertEqual(audit.summarize(self.rows, self.classes, ('six',))['methods']['six']
                         ['strictly_higher_in_both'], [0])

    def test_disallow_duplicate_instruction_wrong_group_and_unknown_row(self):
        for classes in ([[0,1]], [[0,5]], [[0,3],[3,4]], [[0,8]], [[0,0]]):
            with self.subTest(classes=classes), self.assertRaises(ValueError):
                audit.contrasts(self.rows, classes)
        self.rows[5]['video'] = 'x'
        with self.assertRaisesRegex(ValueError, 'cross-group'):
            audit.contrasts(self.rows, self.classes)

    def test_raw_source_binding_and_no_text_export(self):
        rows, manifest = {}, []
        for i, r in self.rows.items():
            video = audit.sha(r['video'].encode())
            task = 'private_' + ('repeat' if i in (0,3,4,5,6) else str(i))
            rows[i] = dict(r, video=video[:16])
            manifest.append(dict(row=i, group=r['group'], video_sha256=video,
                                 reward=r['reference'], frames=r['frames'], task=task))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'source.jsonl'
            def write(records):
                blob = ''.join(json.dumps(r)+'\n' for r in records).encode()
                path.write_bytes(blob)
                return audit.sha(blob)
            classes = audit.derive_classes(rows, path, write(manifest))
            self.assertEqual(classes, self.classes)
            self.assertNotIn('private_', json.dumps(audit.summarize(rows, classes, ('six',))))
            with self.assertRaisesRegex(ValueError, 'source'):
                audit.derive_classes(rows, path, '0'*64)
            with self.assertRaisesRegex(ValueError, 'missing'):
                audit.derive_classes(rows, path, write(manifest[:-1]))
            manifest[2]['reward'] = 5
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                audit.derive_classes(rows, path, write(manifest))

    def test_public_report_and_class_lock(self):
        saved = json.loads(audit.REPORT.read_bytes())
        r = audit.audit(saved=saved)
        self.assertEqual(r, saved)
        self.assertEqual(r['methods']['six']['positive_outputs'], {'1':2,'3':14,'4':4,'UNKNOWN':1})
        self.assertEqual(r['video_only'], dict(max_tp_if_zero_fp=2, min_fp_if_all_tp=43))
        self.assertEqual(r['methods']['fused']['strictly_higher_in_both'], [2230])
        saved['repeated_instruction_rows'].pop()
        with self.assertRaisesRegex(ValueError, 'instruction classes'):
            audit.audit(saved=saved)


if __name__ == '__main__':
    unittest.main()
