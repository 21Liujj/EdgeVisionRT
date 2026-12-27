"""Frozen source selection, box contracts and bounded retrieval with no network."""
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import j13_robointer as tool


def row():
    return dict(episode_name=tool.PILOT[273][2], episode_index=273, frame_index=1, timestamp=.1,
                **{'annotation.origin_shape': '[320, 180]', 'annotation.object_box': '[[5, 10], [300, 150]]',
                   'Q_annotation.object_box': 'Primary', 'annotation.primitive_skill': 'pick'})


class RoboInter(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_source_freeze(self):
        tool.validate_splits()
        self.assertEqual(sum(s[1] for s in tool.PILOT.values()), 1087)
        self.assertEqual(sum(s[1] for s in tool.CONFIRM.values()), 1982)
        self.assertEqual(Counter(s[0] for s in tool.CONFIRM.values()), {'cup': 3, 'bottle': 3, 'bowl': 3})
        name = tool.PILOT[273][2].replace('_2_left', '_1_left')
        category, frames, _, data, video = tool.CONFIRM[1]
        with patch.dict(tool.CONFIRM, {1: (category, frames, name, data, video)}):
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                tool.validate_splits()

    def test_disallow_cross_split_and_duplicate_selection(self):
        for selection in ([], [273, 273], [273, 1], [False], [999]):
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                tool.export(self.root, self.root/'out', episodes=selection)

    def test_xyxy_native_space(self):
        r = tool.annotation(273, 1, row(), 100000000)
        self.assertEqual(r['box'], [5, 10, 300, 150])
        self.assertEqual((r['class_id'], r['category'], r['phase']), (41, 'cup', 'pick'))
        for bad in ('', '[[true,0],[300,100]]', '[[0,0],[1,181]]', '[[0,0],[0,1]]',
                    '[[-1,0],[1,1]]', '[[1,1],[NaN,20]]'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tool.annotation(273, 1, {**row(), 'annotation.object_box': bad}, 100000000)

    def test_wrong_stream_time_or_quality(self):
        for key, value in [('frame_index', True), ('frame_index', 0), ('episode_index', 274),
                           ('episode_name', 'other'), ('timestamp', .11),
                           ('annotation.origin_shape', '[640, 360]'), ('Q_annotation.object_box', 'Secondary')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                tool.annotation(273, 1, {**row(), key: value}, 100000000)
        with self.assertRaisesRegex(ValueError, 'timestamp'):
            tool.annotation(273, 1, row(), 200000000)

    def test_range_and_cache(self):
        entry = tarfile.TarInfo('chunk-000/observation.images.primary/episode_000273.mp4')
        entry.size = 4
        response = BytesIO(entry.tobuf()+b'data')
        response.status = 206
        response.getheader = lambda key: 'bytes 512-1027/846028800'
        spec = (512, 4, tool.sha(b'data'))
        with patch.object(tool, 'urlopen', return_value=response) as opener:
            path = tool.member(self.root, 273, 'videos', spec, True)
            self.assertEqual(opener.call_args.args[0].get_header('Range'), 'bytes=512-1027')
            self.assertEqual(tool.member(self.root, 273, 'videos', spec, True), path)
            path.write_bytes(b'bad!')
            with self.assertRaisesRegex(ValueError, 'digest'):
                tool.member(self.root, 273, 'videos', spec, True)
            opener.assert_called_once()

    def test_full_download_refused(self):
        response = BytesIO()
        response.status = 200
        with patch.object(tool, 'urlopen', return_value=response), self.assertRaisesRegex(ValueError, 'range'):
            tool.fetch_member('data', 'ignored', 0, 100)

    def test_offline_manifest_and_no_overwrite(self):
        path = self.root/'mock.mp4'
        path.write_bytes(b'fake')
        meta = dict(video='videos/mock.mp4', sha256=tool.sha(b'fake'), frames=1)
        record = tool.annotation(273, 1, row(), 100000000)
        out = self.root/'pilot'
        with patch.object(tool, 'read_episode', return_value=(meta, [record], path)):
            report = tool.export(self.root, out, episodes=[273])
            self.assertEqual(json.loads((out/'meta.json').read_bytes()), report)
            self.assertEqual(report['boxes_sha256'], tool.sha((out/'boxes.jsonl').read_bytes()))
            with self.assertRaises(FileExistsError):
                tool.export(self.root, out, episodes=[273])


if __name__ == '__main__':
    unittest.main()
