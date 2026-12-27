"""Host fixtures for read-only telemetry and model admission."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'agent'))
from edgevision_agent import diag_policy as policy


class MonitorTests(unittest.TestCase):
    def test_linux_files_and_edges(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev = root / 'dev'
            dev.mkdir()
            for name in ('video3', 'video0x', 'ttyACM1', 'ttyUSB10', 'ttyS0', 'ttyUSB'):
                (dev / name).touch()
            for i, value in enumerate(('45000', '82050', 'broken', '-273000')):
                zone = root / f'thermal_zone{i}'
                zone.mkdir()
                (zone / 'temp').write_text(value)
            (root / 'meminfo').write_text('MemFree:  55 kB\nMemAvailable:  5120000 kB\n')
            stat = root / 'stat'

            def sample():
                # 100 delta ticks, 70 idle + 5 iowait. Guest must not be counted twice.
                stat.write_text('cpu 100 0 0 20 0 0 0 0 10 0\n')
                with patch.object(policy.time, 'sleep', side_effect=lambda _:
                                  stat.write_text('cpu 125 0 0 90 5 0 0 0 20 0\n')):
                    return monitor.sample()

            with patch.multiple(policy, _PROC=root, _THERMAL=root, _DEV=dev):
                monitor = policy.Monitor()
                first = sample()
                self.assertEqual(first['mem_available_mib'], 5000)
                self.assertEqual(first['cpu_percent'], 25)
                self.assertEqual(first['temp_c'], 82.05)
                self.assertEqual(first['video_nodes'], ['/dev/video3'])
                self.assertEqual(first['serial_nodes'], ['/dev/ttyACM1', '/dev/ttyUSB10'])
                self.assertEqual(first['stream'], 'unknown')
                self.assertEqual(first['alerts'], ['temperature_high'])
                self.assertEqual(first['events'], ['alert:temperature_high'])
                self.assertEqual(sample()['events'], [])
                (root / 'thermal_zone1' / 'temp').write_text('51000')
                (dev / 'video3').unlink()
                loss = sample()
                self.assertIn('clear:temperature_high', loss['events'])
                self.assertIn('alert:video_missing', loss['events'])
                self.assertEqual(sample()['events'], [])
                (dev / 'video4').touch()
                restored = sample()
                self.assertIn('clear:video_missing', restored['events'])
                self.assertIn('added:/dev/video4', restored['events'])
                self.assertEqual(restored['alerts'], [])
                self.assertEqual(sample()['events'], [])

    def test_missing_telemetry_is_not_healthy(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / 'missing'
            with patch.multiple(policy, _PROC=missing, _THERMAL=missing, _DEV=missing):
                sample = policy.Monitor().sample()
        for field in ('cpu_percent', 'temp_c', 'mem_available_mib'):
            self.assertIsNone(sample[field])
        self.assertIn('nodes_unknown', sample['alerts'])
        self.assertEqual(policy.plan(sample, requested=True)['qwen'], 'defer')


class PolicyTests(unittest.TestCase):
    status = dict(video_nodes=['/dev/video0'], mem_available_mib=4350, temp_c=45, cpu_percent=20)

    def test_frame_required_only_for_auto_review(self):
        offline = dict(self.status, video_nodes=[])
        manual = policy.plan(offline, requested=True)
        self.assertEqual((manual['vision'], manual['qwen'], manual['reason']),
                         ('offline', 'allow', 'manual_text'))
        self.assertEqual(policy.plan(offline, age_ms=5, uncertain=True)['qwen'], 'skip')
        for age in (None, -1, float('nan'), float('inf'), True, 100.01):
            result = policy.plan(self.status, age_ms=age, uncertain=True)
            self.assertIn(result['vision'], ('drop', 'offline'))
            self.assertEqual(result['qwen'], 'skip')
        for age in (0, 100):
            self.assertEqual(policy.plan(self.status, age_ms=age, uncertain=True)['qwen'], 'allow')

    def test_priority_and_overload(self):
        result = policy.plan(self.status, age_ms=10, tracking=True)
        self.assertEqual((result['vision'], result['qwen']), ('track', 'skip'))
        self.assertEqual(policy.plan(self.status, age_ms=10)['vision'], 'detect')
        for n, expected in ((1, 'detect'), (2, 'drop')):
            result = policy.plan(self.status, age_ms=5, tracking=True, uncertain=True, backlog=n)
            self.assertEqual(result['vision'], expected)
            self.assertNotEqual(result['qwen'], 'allow')
        for args in (dict(busy=True), dict(backlog=1), dict(backlog=-1), dict(busy=None)):
            self.assertNotEqual(policy.plan(self.status, requested=True, **args)['qwen'], 'allow')

    def test_resources_gate_manual_and_automatic(self):
        for field, values in (('mem_available_mib', [4349, None, '5000']),
                              ('temp_c', [80, None, float('nan')]),
                              ('cpu_percent', [85, None, -1])):
            for value in values:
                for requested in (False, True):
                    with self.subTest(field=field, value=value, requested=requested):
                        result = policy.plan(dict(self.status, **{field: value}), requested=requested,
                                             age_ms=8, uncertain=True)
                        self.assertEqual(result['qwen'], 'defer')
                        self.assertEqual(result['vision'], 'detect')


if __name__ == '__main__':
    unittest.main()
