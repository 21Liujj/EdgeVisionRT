"""Retrieval checks against the project notes and isolated filesystem fixtures."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'agent'))
from edgevision_agent.diag_search import DocIndex


class SearchTest(unittest.TestCase):
    def test_first_hit_cites_real_evidence(self):
        docs = PROJECT / 'docs'
        index = DocIndex(docs)
        questions = (
            ('INT8 为什么没上线', 'j01-ptq.md', 'AP 下降 2.59'),
            ('单片机复位后怎么重新对时', 'j06-hardware.md', '3 组新时间对'),
            ('F407 reset clock', 'j06-hardware.md', '3 组新时间对'),
            ('相机移动后如何重新标定', 'j02-desk-check.md', '重新定位桌面'),
            ('DROID 六帧评分', 'j13-droid28.md', '0/21'),
            ('CAN 已经实测了吗', 'j06-workcell.md', '只有 USB 串口'),
            ('COCO 全量 AP', 'j01-coco-full.md', '37.33'),
        )
        for query, name, evidence in questions:
            with self.subTest(query=query):
                hits = index.search(query)
                self.assertTrue(1 <= len(hits) <= 3)
                self.assertEqual(hits, sorted(hits, key=lambda row: -row['score']))
                row = hits[0]
                self.assertEqual(set(row), {'doc', 'line', 'text', 'score'})
                self.assertEqual(row['doc'], name)
                self.assertIn(evidence, row['text'])
                source = (docs / name).read_text(encoding='utf-8').splitlines()
                self.assertIn(evidence, source[row['line'] - 1])
        for query in ('', '为什么', '明天的天气怎么样', 'unknownWidget', '../secrets.txt'):
            self.assertEqual(index.search(query), [])

    def test_scope_redaction_and_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'other.md').write_text('privateToken', encoding='utf-8')
            (root / 'j01-ptq.md').write_text(
                '~~~bash\nhiddenCommand\n~~~\n'
                'Alpha [说明](../private) /home/private C:\\private 数据\n'
                + ('Alpha ' + '示例' * 200 + '\n') * 5, encoding='utf-8')
            index = DocIndex(root)
            for query in ('privateToken', 'hiddenCommand', 'private'):
                self.assertEqual(index.search(query), [])
            hits = index.search('ALPHA')
            self.assertEqual(len(hits), 3)
            self.assertEqual(hits[0]['line'], 4)
            self.assertIn('说明', hits[0]['text'])
            self.assertNotIn('private', str(hits))
            self.assertNotIn(tmp, str(hits))
            self.assertTrue(all(len(row['text']) <= 300 for row in hits))
            self.assertEqual(DocIndex(root / 'missing').search('Alpha'), [])

    def test_hard_link_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'docs'
            root.mkdir()
            outside = root.parent / 'outside.txt'
            outside.write_text('notPublic', encoding='utf-8')
            os.link(outside, root / 'j01-ptq.md')
            self.assertEqual(DocIndex(root).search('notPublic'), [])

    def test_symlink_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'docs'
            root.mkdir()
            outside = root.parent / 'outside.txt'
            outside.write_text('notPublic', encoding='utf-8')
            try:
                (root / 'j06-hardware.md').symlink_to(outside)
            except OSError:
                if os.name != 'nt':
                    raise
                self.skipTest('Windows symlink creation unavailable')
            self.assertEqual(DocIndex(root).search('notPublic'), [])


if __name__ == '__main__':
    unittest.main()
