"""J05 state machine on synthetic trajectories and causality of the TCN."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'perception'))
from edgevision_perception.interaction import InteractionMachine, replay, suppress_duplicate_hands
from edgevision_perception.scenarios import scenarios


class MachineTest(unittest.TestCase):
    def test_scenarios(self):
        for name, (frames, expected) in scenarios().items():
            with self.subTest(name):
                events, rejects = replay(frames)
                self.assertEqual([(e['kind'], e['reason']) for e in events], expected)
                self.assertEqual(rejects, [])

    def test_late_duplicate_and_resubmitted_frames(self):
        frames = scenarios()['pick_and_place'][0]
        clean = [e['kind'] for e in replay(frames)[0]]
        events, rejects = replay(frames[:40] + [frames[10], frames[39]] + frames[40:])
        self.assertEqual([r['reason'] for r in rejects], ['LATE_FRAME', 'DUPLICATE_FRAME'])
        self.assertEqual([e['kind'] for e in events], clean)
        machine, ids = InteractionMachine(), []
        for frame in frames:
            ids += [e['event_id'] for e in machine.step(frame)[0]]
            ids += [e['event_id'] for e in machine.step(frame)[0]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), len(clean))

    def test_session_change_aborts_the_open_episode(self):
        frames = scenarios()['pick_and_place'][0]
        events, _ = replay([dict(f, generation=2) if f['frame_id'] > 45 else f for f in frames])
        self.assertIn(('UNKNOWN', 'SESSION_CHANGED'), [(e['kind'], e['reason']) for e in events])

    def test_old_generation_or_session_cannot_move_the_machine_back(self):
        frames = scenarios()['pick_and_place'][0]
        machine = InteractionMachine()
        for frame in frames[:30]:
            machine.step(frame)
        for frame in frames[30:35]:
            machine.step(dict(frame, generation=2))
        events, rejects = machine.step(dict(frames[35], generation=1))
        self.assertEqual((events, rejects[0]['reason']), ([], 'STALE_GENERATION'))
        self.assertEqual(machine.key, ('s1', 2))
        machine.step(dict(frames[36], session='s2', generation=1))
        events, rejects = machine.step(dict(frames[37], session='s1', generation=2))
        self.assertEqual((events, rejects[0]['reason']), ([], 'STALE_SESSION'))
        self.assertEqual(machine.key, ('s2', 1))
        for bad in (dict(frames[38], session='s2', generation=1, t_s=float('nan')),
                    dict(frames[38], session='s2', generation=1, frame_id=-1)):
            self.assertEqual(machine.step(bad)[1][0]['reason'], 'INVALID_TIMESTAMP_OR_ID')

    def test_second_hand_cannot_claim_a_held_object(self):
        frames = scenarios()['pick_and_place'][0]
        both = []
        for f in frames:
            second = dict(f['hands'][0], hand_id='h2') if f['t_s'] >= 1.7 else None
            both.append(dict(f, hands=f['hands'] + ([second] if second else [])))
        events, _ = replay(both)
        self.assertIn(('h2', 'UNKNOWN', 'TARGET_HELD_BY_OTHER_HAND'),
                      [(e['hand_id'], e['kind'], e['reason']) for e in events])
        self.assertNotIn('h2', [e['hand_id'] for e in events if e['kind'] in ('MOVE', 'PLACE', 'GRASP_CANDIDATE')])

    def test_nested_hand_box_is_one_hand_but_separate_hands_stay(self):
        hands = [{'box': [299, 197, 395, 282]}, {'box': [299, 225, 386, 280]}, {'box': [380, 197, 476, 282]}]
        kept, dropped = suppress_duplicate_hands(hands, 0.7)
        self.assertEqual((kept, dropped), ([hands[0], hands[2]], [hands[1]]))
        self.assertEqual(suppress_duplicate_hands(hands, 0)[1], [])

    def test_hidden_touched_object_does_not_rearm_after_cancel(self):
        frames = scenarios()['pick_and_place'][0]
        start = next(k for k, f in enumerate(frames) if f['t_s'] >= 1.5)
        changed = [dict(f) for f in frames]
        changed[start]['commands'] = ['cancel']
        changed[start + 3]['objects'] = [dict(o, visible=False) for o in changed[start + 3]['objects']]
        events, _ = replay(changed)
        after = [e['kind'] for e in events if e['frame_id'] > changed[start]['frame_id']]
        self.assertNotIn('APPROACH', after)

    def test_unknown_parameter_is_rejected(self):
        with self.assertRaises(ValueError):
            InteractionMachine(nearby=1)


class CausalTest(unittest.TestCase):
    def test_future_frames_do_not_change_past_outputs(self):
        try:
            import torch
            from edgevision_perception.tcn import CausalTCN, features
        except ImportError as error:
            self.skipTest(str(error))
        torch.manual_seed(0)
        frames = scenarios()['pick_and_place'][0]
        x = features(frames, 'h1', 1)
        changed = [dict(f, hands=[], objects=[]) if f['frame_id'] > 40 else f for f in frames]
        y = features(changed, 'h1', 1)
        torch.testing.assert_close(x[:40], y[:40])
        model = CausalTCN().eval()
        with torch.no_grad():
            torch.testing.assert_close(model(x[None])[0, :40], model(y[None])[0, :40])
            self.assertFalse(torch.allclose(model(x[None])[0, 40:], model(y[None])[0, 40:]))


if __name__ == '__main__':
    unittest.main()
