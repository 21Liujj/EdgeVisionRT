"""J14 generator tests. The MP4 fixture tests byte embedding only, never decoding."""
import base64
import hashlib
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import j14_viewer as viewer


class ViewerTest(unittest.TestCase):
    def write(self, name, *objs):
        file = self.run_dir / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text('\n'.join(json.dumps(o) for o in objs), encoding='utf-8')

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.run_dir = Path(folder.name)
        self.video = self.run_dir / 'fixture.mp4'
        self.video.write_bytes(b'\0\0\0\x18ftypisom' + b'\x85' * (3 * 1024 * 1024 + 1))
        self.page = self.run_dir / 'result.html'
        session = 'test/</script><script>alert("injection")</script>'
        self.frame = dict(session=session, generation=1, frame_id=1, t_ns=0, size=[640, 360],
                          hands=[dict(hand_id='h3', box=[1, 2, 3, 4])],
                          tracks=[dict(visible=False), dict(visible=True, track_id=1, box=[1.5, 2, 3, 4],
                                                            confirmed=True, identity='known', conflicted=True)])
        self.event = dict(geometry='box', kind='PLACE', frame_id=1, hand_id='h3', track_id=1,
                          event_id=session + '/1/h3/1/PLACE/1', t_s=0)
        self.write('vision/tracks.jsonl', self.frame)
        self.write('vision/events.jsonl', self.event, dict(self.event, geometry='mask'))
        self.write('task/decision.json', dict(status='UNKNOWN', reason='MISSING_TASK_EVIDENCE'))

    def build(self, force=False):
        return viewer.build(self.run_dir, self.video, self.page, force)

    def test_single_file_escaping_and_hash(self):
        self.assertEqual(self.build()['task'], 'UNKNOWN')
        page = self.page.read_text(encoding='utf-8')
        self.assertNotIn(self.frame['session'], page)
        self.assertNotIn('innerHTML', page)
        self.assertEqual(page.count('</script>'), 2)
        data = json.loads(page.split('type="application/json">')[1].split('</script>')[0])
        self.assertEqual(data['session'], self.frame['session'])
        self.assertEqual(data['frames']['1']['objects'], [[1, [1.5, 2, 3, 4], False]])
        self.assertEqual([e['geometry'] for e in data['events']], ['box', 'mask'])
        mp4 = re.search('data:video/mp4;base64,([^"]+)', page)[1]
        self.assertEqual(base64.b64decode(mp4, validate=True), self.video.read_bytes())
        script = page.split('<script>')[1].split('</script>')[0]
        digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
        self.assertIn("script-src 'sha256-" + digest + "'", page)

    def test_optional_evidence_and_private_fields(self):
        self.write('device/report.json', dict(mode='PTY_SIMULATION', status='PASS',
                   host_roundtrip={'n': 2, 'p95_us': 4600}, argv=['private-path'],
                   sessions=[dict(generation=1, session_id=23, valid_samples=1, imu_samples=2)]))
        self.write('ground/result.json', dict(selection=1, reason='MODEL_SELECTION',
                                              elapsed_ms=71.1, argv=['private-path']))
        self.write('ros-verify.json', dict(total=4, counts={'perception': 1}, storage='mcap'))
        self.write('task/clearance.json', dict(observations=[dict(geometry='box',
                   place_event_id=self.event['event_id'], status='VISIBLE_HANDS_CLEAR_UNCONFIRMED')]))
        data = viewer.collect(self.run_dir)
        self.assertNotIn('private-path', json.dumps(data))
        self.assertEqual(data['serial']['rtt']['n'], 2)
        self.assertEqual(data['ros']['total'], 4)
        self.assertEqual(len(data['observations']), 1)
        self.assertEqual(data['ground']['selection'], 1)

    def test_independent_bus_data(self):
        report = dict(mode='COMPOSED_FIXTURES', status='FIXTURES_PASS', physical_bus=False,
                      command_sent=False, synchronized_sources=False, checked=1, passed=1,
                      sources=['private-path'], wire_checks=[dict(accepted=True)],
                      scenarios=[dict(vision='correct', can='READY', rtu='recovery',
                                      status='CONFIRMED', expected='CONFIRMED')])
        path = self.run_dir / 'workcell.json'
        self.write(path.name, report)
        self.assertNotIn('private-path', json.dumps(viewer.industrial_report(path)))
        for change in (dict(physical_bus=True), dict(checked=0), dict(synchronized_sources=True),
                       dict(command_sent=True), dict(passed=99), dict(status='FAILED')):
            self.write(path.name, dict(report, **change))
            with self.assertRaises(ValueError):
                viewer.industrial_report(path)

    def test_empty_events_and_missing_hardware(self):
        self.write('vision/events.jsonl')
        data = viewer.collect(self.run_dir)
        self.assertEqual(data['events'], [])
        self.assertFalse(data['serial'] or data['ground'] or data['ros'])

    def test_mismatched_source(self):
        for changed in (dict(generation=2), dict(t_ns=9000), dict(frame_id=2)):
            self.write('vision/tracks.jsonl', dict(self.frame, **changed))
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                self.build()
        self.assertFalse(self.page.exists())

    def test_duplicate_event_and_bad_video(self):
        self.write('vision/events.jsonl', self.event, self.event)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.build()
        self.write('vision/events.jsonl', self.event)
        self.video.write_bytes(b'garbage')
        with self.assertRaisesRegex(ValueError, 'MP4'):
            self.build()
        self.assertFalse(self.page.exists())

    def test_overwrite_requires_flag(self):
        self.page.write_text('existing')
        with self.assertRaises(FileExistsError):
            self.build()
        self.assertEqual(self.page.read_text(), 'existing')
        self.assertGreater(self.build(True)['bytes'], self.video.stat().st_size)


if __name__ == '__main__':
    unittest.main()
