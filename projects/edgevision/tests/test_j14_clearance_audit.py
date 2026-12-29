"""No camera, ROS, MCAP library or GPU needed."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import j05_clearance as clearance
import j11_replay
import j14_clearance_audit as audit
import j14_run


class ReplayTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.vision = self.root / 'vision'
        j11_replay.fixture(self.vision, 'correct')
        self.frames = list(audit.ros.rows(self.vision / 'tracks.jsonl'))
        self.events = list(audit.ros.rows(self.vision / 'events.jsonl'))

    def prepare(self, altered_clearance=False):
        tracks = self.vision / 'tracks.jsonl'
        tracks.write_text(''.join(json.dumps(f) + '\n' for f in self.frames), encoding='utf-8')
        result = clearance.analyze(self.frames, self.events)
        if altered_clearance:
            result['observations'][0]['reliable_ids'] = ['h99']
        result['input_sha256'] = {k: j14_run.digest(self.vision / k) for k in ('tracks.jsonl', 'events.jsonl')}
        j14_run.write(self.root / 'clearance.json', result)
        decision = j11_replay.run(tracks, self.root / 'clearance.json', self.root / 'task')
        j14_run.write(self.vision / 'summary.json', dict(accepted=11, frames_in=11))
        manifest = dict(schema=1, mode='OFFLINE_REPLAY', state='COMPLETE', frames=11, events=2,
                        device_alignment='INDEPENDENT_LOG_ONLY', files=j14_run.artifacts(self.root),
                        task={k: decision[k] for k in ('status', 'reason')})
        j14_run.write(self.root / 'manifest.json', manifest)

    def test_original_owner_two_views_no_task_instruction(self):
        self.prepare()
        report = audit.audit(self.root)
        self.assertIsNone(report['mcap'])
        self.assertEqual(report['events_by_geometry'], {'box': 1, 'mask': 1})
        self.assertEqual(report['task']['status'], 'UNKNOWN')
        self.assertIn('instruction', report['missing'])
        for obs in report['observations']:
            self.assertEqual(obs['clearance'], clearance.TRACKED)
            self.assertEqual(obs['window'], [6, 10])
            self.assertEqual(obs['place_to_window_end_ns'], 500000000)
            self.assertEqual(obs['before_window']['last_owner_frame'], 5)

    def test_new_id_after_gap_does_not_prove_release(self):
        self.frames[5].update(hands=[], hand_ids=[])
        for f in self.frames[6:]:
            f['hands'][0]['hand_id'] = 'h8'
            f['hand_ids'] = ['h8']
        self.prepare()
        obs = audit.audit(self.root)['observations'][0]
        self.assertEqual(obs['clearance'], clearance.UNCONFIRMED)
        self.assertEqual(obs['window'], [7, 11])
        self.assertEqual(obs['before_window']['iou_by_reliable_id'], {'h8': 0.})
        self.assertIsNone(obs['segments'][1]['all_boxes_far'])
        self.assertEqual(obs['segments'][2]['reliable'], ['h8'])

    def test_weak_distant_owner_box_and_later_recovery(self):
        self.frames[5]['hands'][0]['valid'] = [True] * 3 + [False] * 18
        self.prepare()
        obs = audit.audit(self.root)['observations'][0]
        weak = obs['segments'][1]
        self.assertEqual(weak['owner_points'], [3, 3])
        self.assertTrue(weak['all_boxes_far'])
        self.assertEqual(weak['reliable'], [])
        self.assertEqual(obs['window'], [7, 11])

    def test_no_window_preserves_reason(self):
        for f in self.frames[5:]:
            f.update(hands=[], hand_ids=[])
        self.prepare()
        obs = audit.audit(self.root)['observations'][0]
        self.assertEqual(obs['reason'], 'NO_RELIABLE_HAND')
        self.assertNotIn('window', obs)

    def test_rehashed_wrong_id_rejected(self):
        self.prepare(altered_clearance=True)
        with self.assertRaisesRegex(ValueError, 'clearance differs'):
            audit.audit(self.root)

    def test_reconnect_cannot_continue_clip(self):
        self.frames[-1]['generation'] = 2
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'one session'):
            audit.audit(self.root)

    def test_consumer_mismatch_rejected(self):
        j14_run.write(self.root / 'consumer.log', {'lines': 10})
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'consumer counts'):
            audit.audit(self.root)


class McapTest(unittest.TestCase):
    def setUp(self):
        self.expected = [(100, 'decision', {'status': 'UNKNOWN'})]
        header = SimpleNamespace(frame_id='', stamp=SimpleNamespace(sec=0, nanosec=0))
        self.message = (SimpleNamespace(name='edgevision_interfaces/msg/TaskDecision', encoding='ros2msg'),
                        SimpleNamespace(topic='/edgevision/replay/decision', message_encoding='cdr'),
                        SimpleNamespace(log_time=100), SimpleNamespace(header=header, status='UNKNOWN'))

    def test_decoded_fields(self):
        self.assertEqual(audit.compare_messages(self.expected, [self.message]), {'decision': 1})
        self.message[3].status = 'COMPLETED'
        with self.assertRaisesRegex(ValueError, 'value differs'):
            audit.compare_messages(self.expected, [self.message])

    def test_missing_trailing_and_shifted_messages(self):
        for count in (0, 2):
            with self.assertRaisesRegex(ValueError, 'length'):
                audit.compare_messages(self.expected, [self.message] * count)
        self.message[2].log_time += 1
        with self.assertRaisesRegex(ValueError, 'timestamp'):
            audit.compare_messages(self.expected, [self.message])


if __name__ == '__main__':
    unittest.main()
