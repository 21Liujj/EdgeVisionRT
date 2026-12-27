"""Synthetic J11 evidence contracts. No models, capture or hardware."""
import copy
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'tools'))
import j11_task as j11


def fixture():
    """A synthetic 10 Hz move. Null anchors during transport are intentional."""
    frames = [{'session': 'demo', 'generation': 1, 'track_id': 7, 'frame_id': i, 't_s': i / 10,
               'visible': True, 'confirmed': True, 'identity': 'known', 'conflicted': False,
               'anchor_mm': [40, 85] if i < 2 else None if i < 4 else [240, 90]}
              for i in range(11)]
    task = {'session': 'demo', 'generation': 1, 'target_candidates': [7], 'cancelled': False,
            'calibration_valid': True, 'operation_ended': True, 'decision_t_s': 1.05,
            'left_mm': [0, 0, 80, 210], 'red_mm': [200, 0, 297, 210], 'frames': frames,
            'place_event_id': 'demo/1/h1/1/PLACE/3', 'geometry': 'mask'}
    obs = {'session': 'demo', 'generation': 1, 'track_id': 7, 'place_hand_id': 'h1',
           'place_event_id': task['place_event_id'], 'place_frame': 4, 'place_t_s': 0.4,
           'geometry': 'mask', 'status': 'TRACKED_HAND_CLEAR', 'reliable_ids': ['h1'],
           'first_frame': 5, 'first_t_s': 0.5, 'last_frame': 9, 'last_t_s': 0.9, 'samples': 5}
    return {'observations': [obs, dict(obs, geometry='box')]}, task


class TaskTest(unittest.TestCase):
    def test_one_selected_geometry_even_when_event_id_is_shared(self):
        data, task = fixture()
        report = j11.evaluate(data, task)
        self.assertEqual(report['status'], 'COMPLETED')
        self.assertEqual(report['evidence']['geometry'], 'mask')
        self.assertEqual(report['evidence']['clearance_frames'], [5, 9])
        data['observations'].append(data['observations'][0])
        self.assertEqual(j11.evaluate(data, task)['reason'], 'PLACE_NOT_UNIQUE')

    def test_wrong_object_and_transit_are_negative_only_at_observed_end(self):
        data, task = fixture()
        data['observations'][0]['track_id'] = 8
        for frame in task['frames']:
            frame['anchor_mm'] = [40, 85]
        self.assertEqual(j11.evaluate(data, task)['status'], 'NOT_COMPLETED')
        task['frames'][3]['anchor_mm'] = [233, 110]
        self.assertEqual(j11.evaluate(data, task)['reason'], 'TARGET_OUTSIDE_RED')
        task['operation_ended'] = False
        self.assertEqual(j11.evaluate(data, task)['status'], 'UNKNOWN')

    def test_already_in_red_did_not_start_on_left(self):
        data, task = fixture()
        task['frames'][0]['anchor_mm'] = [233, 110]
        self.assertEqual(j11.evaluate(data, task)['reason'], 'START_OUTSIDE_LEFT')

    def test_operator_cancel_takes_precedence(self):
        data, task = fixture()
        self.assertEqual(j11.evaluate(data, dict(task, cancelled=True))['status'], 'CANCELLED')
        self.assertEqual(j11.evaluate({}, {'cancelled': True})['status'], 'CANCELLED')

    def test_fields_are_required_for_success(self):
        data, task = fixture()
        self.assertEqual(j11.evaluate(data)['reason'], 'MISSING_TASK_EVIDENCE')
        for name, record in [('task', task), ('frame', task['frames'][0]), ('obs', data['observations'][0])]:
            for key in list(record):
                with self.subTest(name=name, key=key):
                    value = record.pop(key)
                    self.assertEqual(j11.evaluate(data, task)['status'], 'UNKNOWN')
                    record[key] = value

    def test_no_inferred_clearance_from_place_or_different_hand(self):
        data, task = fixture()
        for change in (dict(status='PLACE'), dict(status='NO_CLEARANCE_EVIDENCE'),
                       dict(status='VISIBLE_HANDS_CLEAR_UNCONFIRMED', reliable_ids=['h6']),
                       dict(reliable_ids=['h6']), dict(place_hand_id='h2', reliable_ids=['h2']),
                       dict(track_id=8), dict(generation=2), dict(session='previous'), dict(samples=2),
                       dict(first_t_s=.3), dict(last_frame=8, last_t_s=.8, samples=4)):
            with self.subTest(change=change):
                bad = copy.deepcopy(data)
                bad['observations'][0].update(change)
                self.assertEqual(j11.evaluate(bad, task)['status'], 'UNKNOWN')
        self.assertEqual(j11.evaluate({'observations': []}, task)['status'], 'UNKNOWN')

    def test_conflict_reconnection_and_gaps_in_middle_block_success(self):
        data, task = fixture()
        for change in (dict(track_id=8), dict(identity='unknown'), dict(visible=False), dict(confirmed=False),
                       dict(conflicted=True), dict(session='new'), dict(generation=2), dict(frame_id=99),
                       dict(t_s=.2), dict(t_s=.39), dict(t_s=float('nan'))):
            with self.subTest(change=change):
                bad = copy.deepcopy(task)
                bad['frames'][3].update(change)
                self.assertEqual(j11.evaluate(data, bad)['status'], 'UNKNOWN')

    def test_freshness_target_regions_and_calibration(self):
        data, task = fixture()
        for change in (dict(target_candidates=[]), dict(target_candidates=[True]), dict(target_candidates=[7, 8]),
                       dict(left_mm=[0, 0, 240, 120]), dict(red_mm=[200, 0, float('inf'), 210]),
                       dict(decision_t_s=1.5), dict(decision_t_s=.99), dict(calibration_valid=False),
                       dict(operation_ended=1), dict(place_event_id='other'), dict(generation=2)):
            with self.subTest(change=change):
                self.assertEqual(j11.evaluate(data, dict(task, **change))['status'], 'UNKNOWN')
        self.assertEqual(j11.evaluate(data, dict(task, decision_t_s=1.2))['reason'], 'CLEARANCE_WINDOW_INVALID')

    def test_anchor_must_stay_stable_in_red_through_clearance_and_end(self):
        data, task = fixture()
        for index, xy in ((0, None), (5, [88, 90]), (7, [248, 90]), (8, [float('nan'), 90]),
                          (9, [199, 90]), (10, None)):
            with self.subTest(index=index, xy=xy):
                bad = copy.deepcopy(task)
                bad['frames'][index]['anchor_mm'] = xy
                self.assertEqual(j11.evaluate(data, bad)['status'], 'UNKNOWN')

    def test_file_replay_preserves_inputs_and_prior_output(self):
        data, task = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            src, extra, out = (root / p for p in ('clearance.json', 'task.json', 'report.json'))
            src.write_text(json.dumps(data))
            extra.write_text(json.dumps(task))
            self.assertEqual(j11.run(src)['status'], 'UNKNOWN')
            report = j11.run(src, extra, out)
            self.assertEqual(report['status'], 'COMPLETED')
            self.assertEqual(json.loads(out.read_text()), report)
            with self.assertRaises(FileExistsError):
                j11.run(src, extra, out)
            self.assertEqual(json.loads(src.read_text()), data)


if __name__ == '__main__':
    unittest.main()
