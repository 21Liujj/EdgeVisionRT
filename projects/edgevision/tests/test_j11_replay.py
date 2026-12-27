"""J05 files -> J05 separation -> J11 task. No models, cameras or hardware."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import j11_replay as tool
import j11_task


class ReplayTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root / 'inputs'
        tool.fixture(self.src, 'correct')
        self.tracks = self.src / 'tracks.jsonl'
        self.data = self.src / 'clearance.json'
        self.cmd = self.src / 'instruction.json'
        self.desk = self.src / 'desk.json'

    def replay(self, name='out', **options):
        args = dict(instruction=self.cmd, calibration=self.desk)
        args.update(options)
        out = self.root / name
        report = tool.run(self.tracks, self.data, out, **args)
        self.assertEqual(json.loads((out / 'decision.json').read_bytes()), report)
        return report

    def alter_rows(self, change):
        rows = [json.loads(line) for line in self.tracks.read_bytes().splitlines()]
        change(rows)
        self.tracks.write_bytes(''.join(json.dumps(r) + '\n' for r in rows).encode())
        # Deliberately pair edited rows with a previously positive PLACE to test adapter safeguards.
        data = json.loads(self.data.read_bytes())
        data['input_sha256']['tracks.jsonl'] = hashlib.sha256(self.tracks.read_bytes()).hexdigest()
        self.data.write_text(json.dumps(data))

    def test_demo_recomputes_five_cases_with_j05_clearance(self):
        out = self.root / 'demo'
        results = tool.demo(out)
        expected = {'correct': ('COMPLETED', 'TARGET_STABLE_IN_RED_AND_HAND_CLEAR'),
                    'wrong_object': ('NOT_COMPLETED', 'TARGET_OUTSIDE_RED'),
                    'held': ('UNKNOWN', 'OPERATION_NOT_ENDED'),
                    'occluded': ('UNKNOWN', 'TARGET_IDENTITY_UNCERTAIN'),
                    'cancelled': ('CANCELLED', 'OPERATOR_CANCELLED')}
        self.assertEqual({k: (v['status'], v['reason']) for k, v in results.items()}, expected)
        held = json.loads((out / 'held/clearance.json').read_bytes())
        self.assertEqual(held['observations'][0]['reason'], 'HAND_NEAR_TARGET')
        wrong = json.loads((out / 'wrong_object/replay/task.json').read_bytes())
        self.assertEqual(wrong['target_candidates'], [7])
        self.assertIsNone(wrong['place_event_id'])

    def test_roundtrip_auto_selects_one_geometry_and_omits_lifted_points(self):
        report = self.replay()
        task = json.loads((self.root / 'out/task.json').read_bytes())
        data = json.loads(self.data.read_bytes())
        self.assertEqual(task['place_event_id'], data['observations'][0]['place_event_id'])
        self.assertEqual(task['geometry'], 'mask')
        self.assertIsNone(task['frames'][2]['anchor_mm'])
        self.assertEqual(report['status'], j11_task.evaluate(data, task)['status'])
        self.assertEqual(report['evidence']['matching_places'], 1)
        self.assertTrue(report['evidence']['synthetic'])
        with self.assertRaises(FileExistsError):
            self.replay()

    def test_no_instruction_does_not_create_target_or_red_zone(self):
        report = self.replay(instruction=None, calibration=None)
        self.assertEqual(report['status'], 'UNKNOWN')
        self.assertEqual(report['reason'], 'MISSING_TASK_EVIDENCE')
        self.assertIn('red_mm', report['evidence']['missing'])
        self.assertTrue(report['evidence']['tracks_sha256_match'])
        self.assertEqual(report['evidence']['track_frames'], 11)
        self.assertIsNone(json.loads((self.root / 'out/task.json').read_bytes()))

    def test_hash_mismatch_and_nonfinite_values(self):
        self.tracks.write_bytes(self.tracks.read_bytes().replace(b'0.95', b'0.93'))
        self.assertEqual(self.replay()['reason'], 'TRACKS_HASH_MISMATCH')
        self.cmd.write_text('{"decision_t_s": NaN}')
        self.assertEqual(self.replay('nan')['reason'], 'NONFINITE_INPUT')

    def test_missing_fields_bounds_regions_and_contacts(self):
        baseline = json.loads(self.cmd.read_bytes())
        self.assertEqual(self.replay(calibration=None)['reason'], 'MISSING_OR_INVALID_CALIBRATION')
        for name in baseline:
            with self.subTest(missing=name):
                changed = baseline.copy()
                del changed[name]
                self.cmd.write_text(json.dumps(changed))
                self.assertEqual(self.replay(name)['status'], 'UNKNOWN')
        for i, edit in enumerate([dict(on_plane_ranges=[[5, 11]]), dict(on_plane_ranges=[[1, 2], [9, 11]]),
                                  dict(first_frame=0), dict(last_frame=12), dict(target_candidates=[7, 8]),
                                  dict(class_id=39), dict(decision_t_s=3), dict(calibration_valid=False)]):
            with self.subTest(edit=edit):
                self.cmd.write_text(json.dumps(dict(baseline, **edit)))
                self.assertEqual(self.replay('bad' + str(i))['status'], 'UNKNOWN')

    def test_bad_stream_or_timestamp_never_bridged(self):
        original = self.tracks.read_bytes()
        for i, edit in enumerate([dict(session='other'), dict(generation=2), dict(t_ns=0),
                                  dict(frame_id=99), dict(size=[640, 360])]):
            with self.subTest(edit=edit):
                self.tracks.write_bytes(original)
                self.alter_rows(lambda rows: rows[3].update(edit))
                self.assertEqual(self.replay(str(i))['status'], 'UNKNOWN')

    def test_duplicate_id_detection_conflict_and_switched_class(self):
        original = self.tracks.read_bytes()
        for i, change in enumerate([lambda t: t[1].update(track_id=7), lambda t: t[1].update(det_index=0),
                                    lambda t: t[0].update(conflicted=True), lambda t: t[0].update(class_id=39),
                                    lambda t: t[0].update(mask=None), lambda t: t.pop(0)]):
            with self.subTest(case=i):
                self.tracks.write_bytes(original)
                self.alter_rows(lambda rows: change(rows[3]['tracks']))
                self.assertEqual(self.replay(str(i))['status'], 'UNKNOWN')

    def test_no_voting_or_best_of_multiple_places(self):
        original = self.data.read_bytes()
        for i, change in enumerate([lambda o: o.append(o[0]), lambda o: o.pop(0),
                                    lambda o: o[0].update(status='VISIBLE_HANDS_CLEAR_UNCONFIRMED'),
                                    lambda o: o[0].update(place_hand_id='h6')]):
            with self.subTest(case=i):
                data = json.loads(original)
                change(data['observations'])
                self.data.write_text(json.dumps(data))
                self.assertEqual(self.replay(str(i))['status'], 'UNKNOWN')

    def test_owner_disappears_or_hand_returns_after_clearance(self):
        self.alter_rows(lambda rows: rows[-1]['hands'][0].update(hand_id='h2'))
        self.assertEqual(self.replay()['reason'], 'PLACING_HAND_LOST')
        self.alter_rows(lambda rows: rows[-1].update(hands=rows[4]['hands']))
        self.assertEqual(self.replay('near')['reason'], 'HAND_NEAR_TARGET')

    def test_real_mapping_calls_j02_only_on_contact_and_propagates_refusal(self):
        # Interface mock only. The real OpenCV implementation has separate J02 tests.
        camera = self.root / 'calibration.yaml'
        camera.write_text('mock')
        mode = {'width': 320, 'height': 240, 'crop': 'none'}
        self.cmd.write_text(json.dumps(dict(json.loads(self.cmd.read_bytes()), mode=mode, session='real')))
        self.desk.write_text(json.dumps(dict(mode=mode, image_size=[320, 240], units='mm',
                                             direction='undistorted_pixel_to_desk_mm')))
        self.alter_rows(lambda rows: [row.update(session='real') for row in rows])
        data = json.loads(self.data.read_bytes())
        for obs in data['observations']:
            obs.update(session='real', place_event_id='real/1/h1/1/PLACE/1')
        self.data.write_text(json.dumps(data))
        module = Mock()
        module.load_calibration.return_value = dict(mode=mode, size=(320, 240))
        module.locate.side_effect = lambda cam, desk, u, v, contact, **kw: dict(valid=True, x_mm=u,
                                                                                y_mm=v, reason=None)
        with patch.dict(sys.modules, cv2=Mock(), j02_calibrate=module):
            self.assertEqual(self.replay(intrinsics=camera)['status'], 'COMPLETED')
            self.assertEqual(module.locate.call_count, 9)
            module.locate.side_effect = None
            module.locate.return_value = dict(valid=False, reason='OUTSIDE_CALIBRATED_REGION')
            self.assertEqual(self.replay('outside', intrinsics=camera)['reason'], 'OUTSIDE_CALIBRATED_REGION')
        self.assertEqual(self.replay('missing')['reason'], 'MISSING_INTRINSICS')
        self.desk.write_text(json.dumps(dict(image_size=[320, 240], units='mm', direction='synthetic_identity')))
        self.assertEqual(self.replay('fake')['reason'], 'SYNTHETIC_CALIBRATION_FORBIDDEN')


if __name__ == '__main__':
    unittest.main()
