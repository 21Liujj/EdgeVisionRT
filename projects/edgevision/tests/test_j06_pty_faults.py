"""Synthetic native trace fixtures. No PTY, device or native binary required."""
from contextlib import nullcontext
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import j06_pty_faults as tool
from j06_protocol import ACK, HELLO, SET_SESSION, TIME_REQUEST, TIME_RESPONSE, Frame


def trace(interval):
    rows, sent = [], {}
    now = 0

    def rx(frame):
        wire = frame.encode().hex()
        rows.append(dict(event='rx_bytes', ms=now, hex=wire))
        rows.append(dict(event='rx_frame', ms=now, type=frame.kind, session_id=frame.sid,
                         sequence=frame.seq, hex=wire))

    def response(rid, code):
        t1, sid = sent[rid]
        t2 = t1 + 100
        rx(Frame(TIME_RESPONSE, rid * 2, sid, t2, struct.pack('<IQQ', rid, t2, t2)))
        now_us = now * 1000 + 1000
        rows.append(dict(event='time_pair', ms=now, session_id=sid, generation=g, request_id=rid,
                         code=code, accepted=code == 0, t1_us=t1, t2_us=t2, t3_us=t2, t4_us=now_us,
                         rtt_us=now_us - t1))

    for g, first, last in ((1, 1, 5), (2, 6, 17), (3, 18, 21)):
        if g == 3:
            rows.append(dict(event='disconnected', ms=now))
            now += 250
        if g != 2:
            rows.append(dict(event='opened', ms=now, generation=g))
        sid = g + 100
        rx(Frame(HELLO, 0, 0, 100, struct.pack('<HHI', 1, 11, 7)))
        rows.append(dict(event='tx_frame', ms=now, generation=g,
                         hex=Frame(SET_SESSION, 0, sid, now * 1000).encode().hex()))
        now += 5
        rx(Frame(ACK, 0, sid, 200, struct.pack('<BBI', SET_SESSION, 0, 0)))
        rows.append(dict(event='handshake_ok', ms=now, generation=g, session_id=sid))
        start, index = now, 0
        for rid in range(first, last + 1):
            local = rid - first
            now = start + min(local, 2) * interval + max(local - 2, 0) * 1000
            sent[rid] = (now * 1000, sid)
            frame = Frame(TIME_REQUEST, local + 1, sid, now * 1000, struct.pack('<I', rid))
            rows.append(dict(event='tx_frame', ms=now, generation=g, hex=frame.encode().hex()))
            if rid in (5, 17, 11):
                continue
            if rid == 10:
                now += 80
                response(10, 4)
                continue
            if rid == 12:
                rows.append(dict(event='clock_status', ms=now, generation=g, associated=False))
                continue
            if rid in (6, 18):
                response(rid - 1, 1)
            if rid == 13:
                response(12, 2)
            response(rid, 0)
            if rid == 6:
                response(6, 2)
            mapped = index % 4 >= 2
            rows.append(dict(event='imu_sample', generation=g, session_id=sid, sample_index=index,
                             valid=False, estimated_host_sample_ns=now * 1000000 if mapped else None))
            rows.append(dict(event='clock_status', ms=now + 1, generation=g, associated=mapped))
            index += 1
    rows.append(dict(event='summary', stopped=True, opens=2, disconnects=1, handshakes=3,
                     time_pairs_accepted=16, time_pairs_rejected=5, time_timeouts=2,
                     rx_frames=sum(r['event'] == 'rx_frame' for r in rows)))
    return rows


def review(rows, interval=200):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'trace.jsonl'
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
        return tool.analyze(path, interval)


class FaultTest(unittest.TestCase):
    def test_fourth_request_returns_to_steady_state_every_generation(self):
        for interval in (200, 1000):
            data = review(trace(interval), interval)
            self.assertEqual(data['disconnect_to_open_ms'], 250)
            self.assertEqual(data['missing_ids'], [5, 10, 11, 12, 17])
            self.assertEqual(data['estimates'], 8)
            self.assertEqual(data['post_expiry_first_to_third_us'], 2001000)
            for row in data['windows']:
                self.assertEqual(row['first_three_intervals_us'], [interval * 1000] * 2 + [1000000])

    def test_wrong_group_or_fast_fourth_request(self):
        with self.assertRaisesRegex(ValueError, 'cadence'):
            review(trace(1000))
        with self.assertRaisesRegex(ValueError, 'cadence'):
            tool.cadence([0, 200000, 400000, 600000], 200)

    def test_premature_estimate_after_expiry(self):
        rows = trace(200)
        next(r for r in rows if r['event'] == 'imu_sample' and r['sample_index'] == 4
             )['estimated_host_sample_ns'] = 123
        with self.assertRaisesRegex(ValueError, 'IMU estimates'):
            review(rows)

    def test_outdated_mapping_is_not_recovery(self):
        rows = trace(200)
        i = next(i for i, r in enumerate(rows) if r['event'] == 'time_pair' and r['request_id'] == 13)
        rows[i + 2]['associated'] = True
        with self.assertRaisesRegex(ValueError, 'clock expiry'):
            review(rows)

    def test_cross_generation_code_and_too_short_delay(self):
        for rid, fields, error in ((5, dict(code=2), 'wrong rejected'),
                                   (10, dict(rtt_us=2000), 'excess RTT'),
                                   (12, dict(t4_us=0), 'did not expire')):
            rows = trace(200)
            next(r for r in rows if r['event'] == 'time_pair' and r['request_id'] == rid).update(fields)
            with self.subTest(rid=rid), self.assertRaisesRegex(ValueError, error):
                review(rows)

    def test_timeout_accounting_and_orderly_stop(self):
        for change in (dict(stopped=False), dict(time_timeouts=1)):
            rows = trace(200)
            rows[-1].update(change)
            with self.assertRaises(ValueError):
                review(rows)

    def test_changed_probe_cannot_open_pty(self):
        with patch.object(sys, 'platform', 'linux'), patch.object(tool.pty, 'terminal') as terminal:
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                tool.simulate(Path(__file__), Path.cwd(), 200, {})
            terminal.assert_not_called()

    def test_timeout_reaps_only_the_child_and_keeps_logs(self):
        process = Mock(returncode=-9)
        process.poll.return_value = None
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, resource=Mock()), \
                patch.object(sys, 'platform', 'linux'), patch.object(tool, 'sha', return_value=tool.PROBE), \
                patch.object(tool.pty, 'terminal', side_effect=lambda: nullcontext((3, 'simulated'))), \
                patch.object(Path, 'symlink_to'), patch.object(tool.subprocess, 'Popen', return_value=process), \
                patch.object(tool, 'exercise', side_effect=TimeoutError('fault')):
            run = {}
            with self.assertRaises(TimeoutError):
                tool.simulate(Path(__file__), Path(tmp), 1000, run)
            process.kill.assert_called_once_with()
            process.wait.assert_called_once_with(timeout=3)
            self.assertEqual(run['probe_exit'], -9)
            self.assertTrue((Path(tmp) / 'probe.jsonl').is_file())
            self.assertTrue((Path(tmp) / 'probe.stderr').is_file())


if __name__ == '__main__':
    unittest.main()
