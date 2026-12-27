"""Pure Python J07 contract tests. No ROS graph, devices or model files needed."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import j07_replay as replay


def frame(i=1, ns=0, session='clip/run', generation=1):
    return dict(session=session, generation=generation, frame_id=i, t_ns=ns,
                t_s=round(ns / 1e9, 6), size=[640, 360], hands=[], tracks=[])


def place(geometry='box'):
    return dict(geometry=geometry, event_id='clip/run/1/h3/1/PLACE/7', kind='PLACE',
                hand_id='h3', track_id=1, frame_id=1, t_s=0.0, episode=1,
                reason=None, candidates=[], evidence={'d': 1.0})


def run(frames, events=(), decision=None):
    report = Mock() if decision else None
    if report:
        report.read_text.return_value = json.dumps(decision)
    with patch.object(replay, 'rows', side_effect=[frames, events]):
        return replay.timeline(Path('fixture'), decision_path=report)


class ReplayTest(unittest.TestCase):
    def test_subpixel_and_missing_fields(self):
        row = frame()
        row['hands'] = [dict(hand_id='h1', box=[1, 1, 3.5, 3], det_score=None,
                             keypoints=[[1.5, 2, 0.8]] * 21, valid=[False] * 21)]
        row['tracks'] = [dict(track_id=1, class_id=39, box=[1, 2, 3, 4],
                              anchor_px=[2.5, 4], visible=True, confirmed=False, conflicted=True,
                              identity='unknown', score=0.0, mask=dict(size=[360, 640], counts='abc'))]
        data = replay.perception(row)
        h, o = data['hands'][0], data['objects'][0]
        self.assertEqual(h['box_px'][2], 3.5)
        self.assertEqual(h['keypoints_xy_px'], [1.5, 2.0] * 21)
        self.assertFalse(h['has_det_score'] or any(h['keypoint_valid']))
        self.assertTrue(o['has_score'] and o['conflicted'] and not o['identity_known'])
        self.assertEqual(o['mask_rle'], 'abc')
        row['tracks'][0]['mask']['size'].reverse()
        with self.assertRaisesRegex(ValueError, 'mask size'):
            replay.perception(row)

    def test_input_gates(self):
        for bad in (dict(t_ns=True), dict(frame_id=-1), dict(size=[1, 0]), dict(hands=[{}] * 5),
                    dict(t_s=float('nan')), dict(session=''), dict(tracks=[{}] * 101)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replay.perception({**frame(), **bad})
        for frames in ([frame(), frame()], [frame(), frame(2, 0)], [frame(generation=2), frame()],
                       [frame(), frame(session='new'), frame(2, 300)]):
            with self.subTest(frames=frames), self.assertRaises(ValueError):
                run(frames)

    def test_two_geometries_and_unknown(self):
        records = run([frame(), frame(2, 33333333)], [place(), place('mask')],
                      dict(status='UNKNOWN', reason='MISSING_TASK_EVIDENCE'))
        self.assertEqual([r[0] for r in records], [1000000000, 1000000001, 1000000002,
                                                   1033333333, 1033333334])
        self.assertEqual([r[1] for r in records], ['perception', 'events', 'events', 'perception', 'decision'])
        self.assertTrue(all(r[2]['is_replay'] for r in records))
        report = records[-1][2]
        self.assertEqual(report['status'], 'UNKNOWN')
        self.assertFalse(report['has_stream'] or report['has_target'] or report['has_last_frame'])

    def test_known_decision(self):
        e = dict(session='clip/run', generation=1, last_frame=2, target_id=1,
                 geometry='mask', place_event_id=place()['event_id'])
        report = dict(status='COMPLETED', reason='OK', evidence=e)
        frames = [frame(), frame(2, 33333333)]
        out = run(frames, [place('mask')], report)[-1][2]
        self.assertTrue(out['has_stream'] and out['has_target'] and out['has_last_frame'])
        self.assertEqual(out['last_frame_t_ns'], 33333333)
        self.assertEqual(json.loads(out['evidence_json']), e)
        with self.assertRaises(KeyError):
            run(frames, [place()], report)

    def test_event_references(self):
        for bad in ([place(), place()], [dict(place(), frame_id=99)], [dict(place(), t_s=0.5)],
                    [dict(place(), hand_id='h2')], [dict(place(), reason='SESSION_CHANGED')]):
            with self.subTest(events=bad), self.assertRaises(ValueError):
                run([frame()], bad)

    def test_boundary_event(self):
        event = dict(place(), kind='UNKNOWN', reason='SESSION_CHANGED',
                     event_id='clip/run/1/h3/1/UNKNOWN/8')
        records = run([frame(), frame(generation=2)], [event])
        self.assertEqual(records[-1][2]['generation'], 2)
        self.assertEqual(records[-1][2]['event_id'], event['event_id'])
        self.assertEqual(records[-1][2]['t_ns'], 0)

    def test_nested_field_mismatch(self):
        actual = SimpleNamespace(hands=[SimpleNamespace(keypoint_valid=(True, False))])
        replay.match(actual, {'hands': [{'keypoint_valid': [True, False]}]}, 'msg')
        with self.assertRaisesRegex(ValueError, 'keypoint_valid'):
            replay.match(actual, {'hands': [{'keypoint_valid': [True, True]}]}, 'msg')


if __name__ == '__main__':
    unittest.main()
