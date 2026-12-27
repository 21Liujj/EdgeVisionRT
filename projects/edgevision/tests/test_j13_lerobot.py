"""Host-side gates, using synthetic rows and decoded frames. No dataset download."""
from fractions import Fraction
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import j13_lerobot as audit


class LeRobotTest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(frame_index=i, index=i + 3, episode_index=1, task_index=0,
                          timestamp=i / 30, action=[0.] * 6, **{'observation.state': [1.] * 6})
                     for i in range(2)]
        self.stream = NS(average_rate=30, time_base=Fraction(1, 15360), codec_context=NS(name='av1'))
        self.feature = dict(dtype='video', shape=[480, 640, 3])
        self.frames = [NS(pts=p, time_base=self.stream.time_base, is_corrupt=False, width=640, height=480)
                       for p in (0, 512)]

    def test_episode_task_and_global_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = root / 'meta'
            meta.mkdir()
            info = dict(codebase_version='v2.1', robot_type='so101_follower', total_episodes=2,
                        total_tasks=1, total_frames=5, fps=30)
            (meta / 'info.json').write_text(json.dumps(info))
            clips = [dict(episode_index=i, tasks=['pick'], length=n) for i, n in enumerate([3, 2])]
            (meta / 'episodes.jsonl').write_text('\n'.join(map(json.dumps, clips)))
            tasks = meta / 'tasks.jsonl'
            tasks.write_text(json.dumps(dict(task_index=0, task='pick')))
            self.assertEqual(audit.metadata(root, 1)[3], 3)
            with self.assertRaises(ValueError):
                audit.metadata(root, -1)
            tasks.write_text(json.dumps(dict(task_index=0, task='wrong')))
            with self.assertRaisesRegex(ValueError, 'task'):
                audit.metadata(root, 1)

    def test_parquet_checks(self):
        self.assertEqual(audit.check_rows(self.rows, 1, 3, 0, 2, 30), 0)
        for field, value in [('index', 0), ('episode_index', True), ('task_index', 7), ('frame_index', 0),
                             ('timestamp', 0), ('timestamp', float('nan')), ('action', [0.] * 5),
                             ('observation.state', [float('inf')] * 6)]:
            rows = [self.rows[0], {**self.rows[1], field: value}]
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.check_rows(rows, 1, 3, 0, 2, 30)
        with self.assertRaises(ValueError):
            audit.check_rows(self.rows[:-1], 1, 3, 0, 2, 30)

    def inspect(self, frames):
        return audit.inspect_view(self.stream, frames, self.feature, 30, self.rows)

    def test_pts_and_count(self):
        report = self.inspect(self.frames)
        self.assertEqual((report['first_pts'], report['last_pts'], report['decoded_frames']), (0, 512, 2))
        for frames in (self.frames[:1], self.frames + self.frames, self.frames[::-1]):
            with self.assertRaises(ValueError):
                self.inspect(frames)
        for change in (dict(pts=None), dict(pts=0), dict(pts=500), dict(width=600), dict(is_corrupt=True)):
            frames = [self.frames[0], NS(**{**vars(self.frames[1]), **change})]
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.inspect(frames)
        self.stream.average_rate = 25
        with self.assertRaisesRegex(ValueError, 'fps'):
            self.inspect(self.frames)


if __name__ == '__main__':
    unittest.main()
