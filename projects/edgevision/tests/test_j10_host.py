"""Host scoring adapter guards, without torch, weights or devices."""
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from j10_host import decode, read_inputs


class HostTest(unittest.TestCase):
    def test_cache_scope(self):
        from j10_host_cache import OneImage, schedule
        rows = [{'image_sha256': k} for k in 'bab']
        self.assertEqual(''.join(r['image_sha256'] for r in schedule(rows)), 'abb')
        try:
            import torch
        except ImportError:
            self.skipTest('torch is required for exact tensor comparison')
        cached = OneImage(lambda x, grid: object())
        pixels, grid = torch.tensor([1.0]), torch.tensor([1])
        a = cached(pixels, grid)
        self.assertIs(cached(pixels.clone(), grid.clone()), a)
        pixels.add_(1)
        self.assertIsNot(cached(pixels, grid), a)
        grid.add_(1)
        cached(pixels, grid)
        cached(pixels.double(), grid)
        self.assertEqual((cached.calls, cached.hits), (5, 1))

    def test_strict_output(self):
        self.assertEqual(decode(' 5\n'), (5, 'rated'))
        self.assertEqual(decode('UNKNOWN'), ('UNKNOWN', 'abstain'))
        self.assertEqual(decode('5', False), ('UNKNOWN', 'invalid'))
        for text in ('', '5.', '０', '0', '5 or 4', '5\nUNKNOWN', '6', '５'):
            self.assertEqual(decode(text), ('UNKNOWN', 'invalid'))

    def test_only_anonymous_six(self):
        row = dict(sample_id='a'*16, image_sha256='1'*64, layout='six', task='Pick the cup')
        with TemporaryDirectory() as d:
            folder = Path(d)
            def load(*items):
                (folder/'inputs.jsonl').write_text(''.join(json.dumps(item)+'\n' for item in items))
                return read_inputs(folder)
            self.assertEqual(load(row), [row])
            for items in ((), (dict(row, score=5),), (row, row), (dict(row, layout='last'),),
                          (dict(row, image_sha256='../bad'),)):
                with self.assertRaises(ValueError):
                    load(*items)


if __name__ == '__main__':
    unittest.main()
