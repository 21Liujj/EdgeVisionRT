"""Wire v1 offline fixtures. No UART, modem control or firmware required."""
import binascii
import io
import json
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from j06_protocol import ACK, HELLO, SET_SESSION, TIME_REQUEST, TIME_RESPONSE, Frame, Parser
from j06_serial import audit, ranks, verify_simulation


# Generated independently using the donor tools/mock_mcu.py. Includes the
# donor test_edge_protocol.cc HELLO and both 64-bit MCU timing fields.
SID = 0x12345678
RID = 0x01020304
VECTORS = [
    (Frame(HELLO, 42, 0, 0x000A1B2C3D4E5F6F, struct.pack('<HHI', 0x102, 0x304, 5)),
     'a55a010108002a000000000000006f5f4e3d2c1b0a00020104030500000070db'),
    (Frame(SET_SESSION, 0, SID, 1000000),
     'a55a01020000000000007856341240420f0000000000fb0b'),
    (Frame(ACK, 0, SID, 1001000, struct.pack('<BBI', SET_SESSION, 0, 0)),
     'a55a01040600000000007856341228460f00000000000200000000006efc'),
    (Frame(TIME_REQUEST, 1, SID, 2000000, struct.pack('<I', RID)),
     'a55a01210400010000007856341280841e000000000004030201e405'),
    (Frame(TIME_RESPONSE, 1, SID, 2001000, struct.pack('<IQQ', RID, 2000900, 2001000)),
     'a55a01221400010000007856341268881e00000000000403020104881e000000000068881e0000000000d3a3'),
]


def trace():
    records = [dict(event='opened', generation=1, ms=0)]
    for i, (frame, data) in enumerate(VECTORS):
        if frame.kind in (SET_SESSION, TIME_REQUEST):
            records.append(dict(event='tx_frame', generation=1, ms=i, hex=data))
        else:
            records.extend([dict(event='rx_bytes', ms=i, hex=data[:8]),
                            dict(event='rx_bytes', ms=i, hex=data[8:]),
                            dict(event='rx_frame', type=frame.kind, session_id=frame.sid,
                                 sequence=frame.seq, ms=i, hex=data)])
        if frame.kind == ACK:
            records.append(dict(event='handshake_ok', generation=1, session_id=SID, ms=i))
    records.append(dict(event='time_pair', session_id=SID, generation=1, request_id=RID, accepted=True,
                        t1_us=2000000, t2_us=2000900, t3_us=2001000, t4_us=2002600, rtt_us=2500))
    records.append(dict(event='summary', opens=1, disconnects=0, handshakes=1, rx_frames=3,
                        time_pairs_accepted=1, time_pairs_rejected=0, time_timeouts=0))
    return records


def review(records):
    path = Mock()
    path.open.return_value = io.StringIO(''.join(json.dumps(row) + '\n' for row in records))
    return audit(path)


def restart_trace():
    """One USB open, three accepted pairs, a pending request, then a new HELLO."""
    rows = trace()[:-1]
    for rid in (RID + 1, RID + 2, RID + 3):
        seq = rid - RID + 1
        req = Frame(TIME_REQUEST, seq, SID, 2000000, struct.pack('<I', rid))
        rows.append(dict(event='tx_frame', generation=1, ms=seq + 3, hex=req.encode().hex()))
        if seq == 4:
            break
        reply = Frame(TIME_RESPONSE, seq, SID, 2001000, struct.pack('<IQQ', rid, 2000900, 2001000))
        rows.extend([dict(event='rx_bytes', ms=seq + 3, hex=reply.encode().hex()),
                     dict(event='rx_frame', type=TIME_RESPONSE, session_id=SID, sequence=seq,
                          ms=seq + 3, hex=reply.encode().hex()),
                     dict(trace()[-2], request_id=rid)])
    rows.append(dict(event='clock_status', generation=1, ms=8, associated=True))
    for i, (frame, _) in enumerate(VECTORS[:3]):
        sid = SID + 1 if frame.sid else 0
        data = Frame(frame.kind, frame.seq, sid, frame.timestamp_us, frame.payload).encode().hex()
        if frame.kind == SET_SESSION:
            rows.append(dict(event='tx_frame', generation=2, ms=10, hex=data))
        else:
            rows.extend([dict(event='rx_bytes', ms=9+i, hex=data),
                         dict(event='rx_frame', type=frame.kind, session_id=sid,
                              sequence=frame.seq, ms=9+i, hex=data)])
    return rows + [dict(event='handshake_ok', generation=2, session_id=SID+1, ms=11),
                   dict(event='clock_status', generation=2, ms=12, associated=False),
                   dict(trace()[-1], handshakes=2, rx_frames=7, time_pairs_accepted=3)]


class ResetTest(unittest.TestCase):
    def test_inflight_request_survives_in_audit_only(self):
        report = review(restart_trace())
        self.assertEqual([s['accepted_pairs'] for s in report['sessions']], [3, 0])
        self.assertEqual([s['hello_to_ack_ms'] for s in report['sessions']], [2, 2])
        self.assertEqual(report['unaccepted_requests'],
                         [dict(generation=1, session_id=SID, request_id=RID+3, ms=7)])
        self.assertEqual(report['time_timeouts'], 0)

    def test_clock_must_be_rebuilt(self):
        rows = restart_trace()
        rows[-2]['associated'] = True
        with self.assertRaisesRegex(ValueError, 'three fresh pairs'):
            review(rows)

    def test_cannot_publish_old_sample_or_premature_estimate(self):
        rows = restart_trace()
        rows.insert(-1, dict(event='imu_sample', generation=1, session_id=SID,
                             valid=False, estimated_host_sample_ns=123))
        with self.assertRaisesRegex(ValueError, 'stale IMU'):
            review(rows)
        rows[-2].update(generation=2, session_id=SID+1)
        with self.assertRaisesRegex(ValueError, 'three fresh pairs'):
            review(rows)


class ProtocolTest(unittest.TestCase):
    def test_vectors(self):
        self.assertEqual(binascii.crc_hqx(b'123456789', 0xffff), 0x29b1)
        for frame, wire in VECTORS:
            self.assertEqual(Frame.decode(bytes.fromhex(wire)), frame)
            self.assertEqual(frame.encode().hex(), wire)

    def test_every_split_and_glued_frames(self):
        for frame, wire in VECTORS:
            data = bytes.fromhex(wire)
            for cut in range(len(data)):
                parser = Parser()
                self.assertEqual(parser.feed(data[:cut], 0), [])
                self.assertEqual(parser.feed(data[cut:] + data, 1), [frame, frame])

    def test_noise_crc_length_version_and_resync(self):
        frame, wire = VECTORS[0]
        data = bytes.fromhex(wire)
        parser = Parser()
        bad = [data[:2] + b'\x03' + data[3:], data[:4] + b'\x01\x01' + data[6:],
               data[:4] + b'\x06' + data[5:], data[:-1] + b'\x00']
        self.assertEqual(parser.feed(b'noise' + b''.join(bad) + data[:7] + data, 0), [frame])
        for key in ('crc', 'length', 'version', 'type_length'):
            self.assertGreaterEqual(parser.errors[key], 1)

    def test_partial_frame_timeout_starts_at_sync(self):
        parser = Parser()
        data = VECTORS[2][0].encode()
        parser.feed(data[:4], 0)
        parser.feed(data[4:8], 199)
        self.assertEqual(parser.feed(data[8:] + data, 200), [VECTORS[2][0]])
        self.assertEqual(parser.errors['partial_timeout'], 1)

    def test_maximum_unknown_payload_and_trailing_bytes(self):
        frame = Frame(0xfe, 0xffffffff, 1, 2**64 - 1, bytes(256))
        data = frame.encode()
        parser = Parser()
        self.assertEqual(parser.feed(b'x' * 10000 + data[:-1], 0), [])
        self.assertEqual(len(parser.buf), 279)
        self.assertEqual(parser.feed(data[-1:], 1), [frame])
        with self.assertRaises(ValueError):
            Frame.decode(data + b'x')
        with self.assertRaises(ValueError):
            Frame(0xfe, 1, 1, 0, bytes(257)).encode()


class AuditTest(unittest.TestCase):
    def test_host_elapsed_is_distinct_from_adjusted_rtt(self):
        report = review(trace())
        self.assertEqual(report['host_roundtrip']['p50_us'], 2600)
        self.assertEqual(report['adjusted_rtt']['p95_us'], 2500)
        self.assertEqual(report['time_accepted'], 1)
        self.assertEqual(ranks([])['p50_us'], 'NA')
        self.assertEqual(ranks(range(1, 21))['p95_us'], 19)

    def test_crc_or_record_corruption(self):
        for name in ('rx_bytes', 'rx_frame', 'tx_frame'):
            records = trace()
            event = next(r for r in records if r['event'] == name)
            event['hex'] = '00' + event['hex'][2:]
            with self.assertRaises(ValueError):
                review(records)

    def test_incorrect_time_pairs_and_stale_session(self):
        for key in ('generation', 'session_id', 'request_id', 'rtt_us', 't1_us', 't2_us', 't3_us', 't4_us'):
            records = trace()
            records[-2][key] += 1
            with self.assertRaises(ValueError, msg=key):
                review(records)

    def test_duplicate_reply_must_not_count_twice(self):
        records = trace()
        records[-1]['rx_frames'] += 1
        records[-1]['time_pairs_accepted'] += 1
        records[-1:-1] = records[-5:-1]
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            review(records)

    def test_duplicate_request_id_after_first_match(self):
        records = trace()
        records[-1:-1] = records[-6:-1]
        with self.assertRaisesRegex(ValueError, 'duplicate request_id'):
            review(records)

    def test_mcu_clock_regression_in_one_session(self):
        records = trace()
        request = Frame(TIME_REQUEST, 2, SID, 3000000, struct.pack('<I', RID + 1))
        reply = Frame(TIME_RESPONSE, 2, SID, 9000, struct.pack('<IQQ', RID + 1, 8000, 9000))
        records[-1:-1] = [
            dict(event='tx_frame', generation=1, hex=request.encode().hex()),
            dict(event='rx_bytes', ms=6, hex=reply.encode().hex()),
            dict(event='rx_frame', type=TIME_RESPONSE, session_id=SID, sequence=2, hex=reply.encode().hex()),
            dict(event='time_pair', generation=1, session_id=SID, accepted=True, request_id=RID + 1,
                 t1_us=3000000, t2_us=8000, t3_us=9000, t4_us=3002000, rtt_us=1000)]
        with self.assertRaisesRegex(ValueError, 'regressed'):
            review(records)

    def test_missing_clock_observer_record(self):
        records = trace()
        records[-2] = dict(event='clock_status')
        records[-1]['time_pairs_accepted'] = 0
        with self.assertRaisesRegex(ValueError, 'unlogged TIME_RESPONSE'):
            review(records)

    def test_incomplete_fault_injection(self):
        with self.assertRaisesRegex(ValueError, 'missing injected crc'):
            verify_simulation(review(trace()))

    def test_old_handshake_probe_has_no_clock_measurements(self):
        records = [dict(event='opened', baud=115200)]
        for frame, data in VECTORS[:3]:
            if frame.kind == SET_SESSION:
                records.append(dict(event='tx', hex=data))
            else:
                records.append(dict(event='rx', hex=data, type=frame.kind, sequence=frame.seq,
                                    session_id=frame.sid, payload_length=len(frame.payload)))
        records.append(dict(event='handshake_ok', code=0, tx_frames=1, rx_frames=2, generation=1,
                            session_id=SID, elapsed_ms=800))
        report = review(records)
        self.assertFalse(report['raw_chunks_available'])
        self.assertEqual(report['host_roundtrip']['n'], 0)

    def test_matching_handshake_required(self):
        records = trace()
        ack = Frame(ACK, 0, SID, 1001000, struct.pack('<BBI', SET_SESSION, 0, 99)).encode().hex()
        index = next(i for i, row in enumerate(records) if row.get('type') == ACK)
        records[index]['hex'] = ack
        records[index - 1]['hex'] = ack[8:]
        with self.assertRaisesRegex(ValueError, 'without valid ACK'):
            review(records)
        with self.assertRaisesRegex(ValueError, 'summary'):
            review(trace()[:-1])


if __name__ == '__main__':
    unittest.main()
