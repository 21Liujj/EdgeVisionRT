"""Offline fixtures only. No device paths, CAN sockets or board dependencies."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from j06_can import CAN_ID, FAULT, READY, STARTING, Heartbeat, Monitor, fixture, main, replay, selftest


def row(ms, seq=0, gen=1, tick=None, status=READY, fault=0):
    payload = Heartbeat(seq, gen, status, fault, ms if tick is None else tick)
    return dict(at_ms=ms, can_id=CAN_ID, data=payload.encode().hex())


class BenchTest(unittest.TestCase):
    def test_wire_vector(self):
        self.assertEqual(CAN_ID, 0x181)
        beat = Heartbeat(254, 7, FAULT, 42, 0x12345678)
        raw = bytes.fromhex('fe07022a78563412')
        self.assertEqual(beat.encode(), raw)
        self.assertEqual(Heartbeat.decode(raw), beat)
        for bad in [raw[:-1], raw + b'\0', bytes.fromhex('0001030000000000'),
                    bytes.fromhex('0001020000000000'), bytes.fromhex('000101ff00000000')]:
            with self.assertRaises(ValueError):
                Heartbeat.decode(bad)
        for bad in [(-1, 1, READY, 0, 0), (0, 256, READY, 0, 0), (1, 1, 1, 0, 2**32),
                    (True, 1, READY, 0, 0), (1, 1, STARTING, 1, 0)]:
            with self.assertRaises(ValueError):
                Heartbeat(*bad)

    def test_unsupported_and_malformed_do_not_seed_node(self):
        m = Monitor()
        for flag in ('rtr', 'extended', 'fd', 'error'):
            self.assertEqual(m.step({**row(0), flag: True})['result'], 'unsupported')
        for fields in [dict(can_id=0x800), dict(can_id=True), dict(data='zz'),
                       dict(data='1'), dict(data='00' * 9), dict(dlc=7), dict(dlc=8.0)]:
            self.assertEqual(m.step({**row(0), **fields})['result'], 'malformed')
        self.assertFalse(m.step(dict(at_ms=0))['bus_active'])
        self.assertEqual(m.step({**row(0), 'data': '11'})['result'], 'wrong_length')
        bad = m.step({**row(0), 'data': '0001020000000000'})
        self.assertEqual(bad['result'], 'bad_status')
        self.assertTrue(bad['bus_active'])
        self.assertEqual(bad['state'], 'UNSEEN')
        self.assertIsNone(bad['last_accepted'])

    def test_stale_bus_and_node_are_independent(self):
        m = Monitor()
        self.assertEqual(m.step(row(0))['state'], 'CONFIRMING')
        self.assertTrue(m.step(row(100, 1))['node_ready'])
        self.assertTrue(m.step(dict(at_ms=399))['node_ready'])
        self.assertEqual(m.step(dict(at_ms=400))['state'], 'STALE')
        self.assertFalse(m.step(dict(at_ms=401))['bus_active'])
        self.assertEqual(m.step(row(1099, 1, tick=100))['result'], 'duplicate')
        other = m.step(dict(at_ms=1100, can_id=12, data='01'))
        self.assertEqual(other['state'], 'OFFLINE')
        self.assertTrue(other['bus_active'])
        self.assertEqual(other['heartbeat_age_ms'], 1000)
        self.assertEqual(m.step(row(1200, 2))['state'], 'CONFIRMING')
        self.assertTrue(m.step(row(1300, 3))['node_ready'])
        self.assertEqual(m.counts['stale_entries'], 1)
        self.assertEqual(m.counts['offline_entries'], 1)

    def test_silence_without_polls_and_simultaneous_frames(self):
        result = replay([row(0), row(100, 1), row(1100, 2), row(1100, 3, tick=1200),
                         row(1200, 4, tick=1300)])
        self.assertEqual([s['node_ready'] for s in result['trace']], [False, True, False, False, True])
        self.assertEqual(result['counts']['stale_entries'], 1)
        self.assertEqual(result['counts']['offline_entries'], 1)

    def test_rollovers_generation_change_and_late_old_node(self):
        m = Monitor()
        m.step(row(0, 255, 255, 0xfffffffe))
        self.assertTrue(m.step(row(100, 0, 255, 1))['node_ready'])
        reboot = m.step(row(200, 0, 0, 0))
        self.assertEqual(reboot['state'], 'CONFIRMING')
        for old in (255, 128):
            self.assertEqual(m.step(row(210, 1, old))['result'], 'old_generation')
        self.assertTrue(m.step(row(300, 1, 0))['node_ready'])
        self.assertEqual(m.counts['generation_changes'], 1)
        self.assertEqual(m.counts['sequence_holes'], 0)

    def test_conflicts_and_out_of_order_do_not_refresh(self):
        m = Monitor()
        m.step(row(0, 4, tick=500))
        for event, reason in [
                (row(20, 4, tick=500), 'duplicate'), (row(40, 4, tick=501), 'sequence_conflict'),
                (row(50, 3), 'out_of_order'), (row(60, 132), 'out_of_order'),
                (row(90, 5, tick=499), 'tick_not_forward'),
                (row(100, 5, tick=500 + 2**31), 'tick_not_forward')]:
            sample = m.step(event)
            self.assertEqual(sample['result'], reason)
            self.assertEqual(sample['heartbeat_age_ms'], event['at_ms'])
        self.assertEqual(m.step(row(300, 5, tick=600))['state'], 'CONFIRMING')
        self.assertEqual(m.counts['accepted'], 2)

    def test_fault_and_gap_require_new_confirmation(self):
        m = Monitor()
        history = [row(0), row(100, 1), row(200, 4), row(300, 5),
                   row(400, 6, status=FAULT, fault=42), row(500, 7), row(600, 8)]
        states = [m.step(e) for e in history]
        self.assertEqual([s['state'] for s in states], [
            'CONFIRMING', 'READY', 'CONFIRMING', 'READY', 'FAULT', 'CONFIRMING', 'READY'])
        self.assertEqual(states[4]['last_accepted']['fault'], 42)
        self.assertEqual(m.counts['sequence_holes'], 2)

    def test_bad_timeline_rejected(self):
        for events in [[], [None], [{}], [dict(at_ms=-1)], [dict(at_ms=True)],
                       [row(100), row(99)], [dict(at_ms=0, unexpected=True)]]:
            with self.assertRaises(ValueError):
                replay(events)

    def test_reference_counts_and_evidence(self):
        r = replay(fixture())
        selftest(r)
        self.assertFalse(r['physical_can_tested'])
        self.assertEqual(r['vision'], 'NOT_OBSERVED')
        self.assertEqual((r['frame_count'], r['event_count']), (16, 18))
        self.assertEqual(r['counts']['accepted'], 11)
        r['counts']['accepted'] = 12
        with self.assertRaises(ValueError):
            selftest(r)

    def test_cli_replay_and_no_overwrite(self):
        def invoke(*args):
            with patch.object(sys, 'argv', ['j06_can.py', *map(str, args)]), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                main()

        with tempfile.TemporaryDirectory() as tmp:
            sim, audit = Path(tmp) / 'sim', Path(tmp) / 'audit'
            invoke('selftest', '--out', sim)
            log = sim / 'events.jsonl'
            invoke('replay', '--log', log, '--out', audit)
            src = json.loads((sim / 'report.json').read_text(encoding='utf-8'))
            dst = json.loads((audit / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(src['status'], 'SIMULATION_PASS')
            self.assertEqual(dst['status'], 'REPLAY_COMPLETE')
            self.assertEqual(dst['input_sha256'], hashlib.sha256(log.read_bytes()).hexdigest())
            self.assertEqual(src['trace'], dst['trace'])
            self.assertEqual(src['counts'], dst['counts'])
            with self.assertRaises(SystemExit):
                invoke('selftest', '--out', sim)
            with self.assertRaises(SystemExit):
                invoke('replay', '--log', sim)


if __name__ == '__main__':
    unittest.main()
