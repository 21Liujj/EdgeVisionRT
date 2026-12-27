"""Post-PLACE evidence is observational. Synthetic inputs, no model dependencies."""
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'tools'))
import j05_clearance as tool


def hand(hid='h1', x=20, points=12):
    return {'hand_id': hid, 'box': [x, 90, x + 80, 180],
            'valid': [i < points for i in range(21)]}


def frames(n=6):
    return [{'frame_id': i, 'session': 'a', 'generation': 1, 'size': [640, 360],
             't_s': i / 10, 'hands': [hand(x=185 if i == 0 else 20)],
             'tracks': [{'track_id': 7, 'class_id': 39, 'visible': True, 'confirmed': True,
                         'conflicted': False, 'identity': 'known', 'box': [200, 90, 260, 200],
                         'anchor_px': [230 + i % 2, 198],
                         'mask': {'size': [360, 640], 'counts': 'fixture'}}]} for i in range(n)]


def event(i=0, kind='PLACE', reason=None, hid='h1', geometry='mask'):
    return {'frame_id': i, 't_s': i / 10, 'hand_id': hid, 'track_id': 7, 'geometry': geometry,
            'kind': kind, 'reason': reason, 'event_id': f'a/1/{hid}/1/{kind}/{i}'}


def observe(sequence, *events):
    return tool.analyze(sequence, [event(), *events])['observations'][0]


class ClearanceTest(unittest.TestCase):
    def test_continuous_original_hand(self):
        result = observe(frames())
        self.assertEqual(result['status'], tool.TRACKED)
        self.assertEqual((result['first_frame'], result['last_frame'], result['samples']), (1, 5, 5))
        self.assertEqual(result['min_box_gap_px'], 100)
        self.assertEqual(result['anchor_diameter_px'], 1)
        self.assertEqual(observe(frames(5))['status'], tool.NONE)

    def test_lost_id_and_other_hand_never_count_as_confirmed(self):
        seq = frames(9)
        seq[1]['hands'] = []
        for f in seq[2:]:
            f['hands'] = [hand('h6')]
        report = tool.analyze(seq, [event(), event(4, 'UNKNOWN', 'HAND_LOST')])
        self.assertEqual(report['counts_by_geometry']['mask'], {tool.UNCONFIRMED: 1})
        self.assertEqual(report['observations'][0]['reliable_ids'], ['h6'])
        seq[3]['hands'] = [hand()]
        self.assertEqual(observe(seq[:7])['status'], tool.NONE)

    def test_nearby_weak_hand_still_vetoes_clearance(self):
        for hs in ([], [hand(points=4)], [hand(), hand('h2', x=180, points=0)],
                   [hand(x=114)], [hand(), hand()], [hand(x=800)]):
            with self.subTest(hands=hs):
                seq = frames()
                seq[3]['hands'] = hs
                self.assertEqual(observe(seq)['status'], tool.NONE)

    def test_overlap_then_new_window(self):
        seq = frames(9)
        for f in seq[1:4]:
            f['hands'] = [hand(x=130)]
        result = observe(seq)
        self.assertEqual((result['status'], result['first_frame']), (tool.TRACKED, 4))

    def test_missing_or_ambiguous_target(self):
        for change in (dict(visible=False), dict(confirmed=False), dict(conflicted=True),
                       dict(identity='unknown'), dict(mask=None), dict(anchor_px=[700, 80]),
                       dict(track_id=9), dict(class_id=41), dict(box=[10, 40, 10, 30])):
            with self.subTest(change=change):
                seq = frames(10)
                seq[2]['tracks'][0].update(change)
                self.assertEqual(observe(seq)['status'], tool.NONE)
        seq = frames()
        seq[1]['tracks'] *= 2
        self.assertEqual(observe(seq)['status'], tool.NONE)

    def test_anchor_motion_and_timing_breaks(self):
        seq = frames()
        seq[3]['tracks'][0]['anchor_px'][0] += 15
        self.assertEqual(observe(seq)['status'], tool.NONE)
        for change in (dict(session='new'), dict(generation=2), dict(size=[1280, 720]),
                       dict(frame_id=11), dict(t_s=.7), dict(t_s=.1)):
            seq = frames(10)
            seq[2].update(change)
            self.assertEqual(observe(seq)['status'], tool.NONE)

    def test_cancel_conflicts_and_competitors(self):
        for stop in (event(1, 'CANCELLED', 'OPERATOR_CANCEL'),
                     event(3, 'UNKNOWN', 'TARGET_HELD_BY_OTHER_HAND', 'h2'),
                     event(2, 'UNKNOWN', 'TARGET_ID_CONFLICT'), event(2, 'MOVE'),
                     dict(event(2, 'UNKNOWN', 'AMBIGUOUS_TARGET'), track_id=-1, candidates=[7, 9])):
            self.assertEqual(observe(frames(10), stop)['status'], tool.NONE)

    def test_separate_geometries_and_reused_frame_ids(self):
        seq = frames() + [dict(f, generation=2) for f in frames()]
        report = tool.analyze(seq, [event(), event(geometry='box'), event(1, 'CANCELLED')])
        self.assertEqual(report['counts_by_geometry'], {'mask': {tool.NONE: 1}, 'box': {tool.TRACKED: 1}})
        with self.assertRaises(ValueError):
            tool.analyze(seq, [dict(event(), event_id='')])

    def test_files_preserved_and_no_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / 'tracks.jsonl').write_text('\n'.join(map(json.dumps, frames())))
            (root / 'events.jsonl').write_text('')
            dest = root / 'result.json'
            result = tool.run(root, dest)
            self.assertEqual(result['observations'], [])
            self.assertEqual(json.loads(dest.read_text()), result)
            with self.assertRaises(FileExistsError):
                tool.run(root, dest)


if __name__ == '__main__':
    unittest.main()
