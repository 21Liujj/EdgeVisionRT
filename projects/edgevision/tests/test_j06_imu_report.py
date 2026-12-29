"""Deterministic bridge traces; neither a board nor a serial port is required."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from j06_imu_report import Session, check_time, report
from j06_protocol import ACK, HELLO, IMU, SENSOR_INFO, SET_SESSION, Frame


def read(rows, known_bias=None):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'input.jsonl'
        path.write_text(''.join(json.dumps(row)+'\n' for row in rows), encoding='utf8')
        return report(path, known_bias)


def rx(frame):
    return [dict(event='rx_bytes', hex=frame.encode().hex(), ms=10),
            dict(event='rx_frame', type=frame.kind, session_id=frame.sid, sequence=frame.seq,
                 hex=frame.encode().hex(), ms=10)]


def sample(index, sensor=1, axes=(0, 0, 16384, 0, 0, 0), quality=384, sid=1, wire=1):
    frame = Frame(IMU, 111, sid, sensor, struct.pack('<I6hH', index, *axes, wire))
    scale = not quality & 3
    event = dict(event='imu_sample', generation=sid, session_id=sid, sample_index=index,
                 raw_axes=list(axes), sensor_time_us=sensor, host_rx_mono_ns=sensor*1000+100,
                 accel_mps2=[x*9.80665/16384 for x in axes[:3]] if scale else None,
                 gyro_rads=[x*3.141592653589793/180/131 for x in axes[3:]] if scale else None,
                 quality_flags=quality, wire_flags=wire, scale_known=scale,
                 valid=not quality & ~(128|512), coordinate_frame=0, timestamp_kind=2 if scale else 0,
                 clock_theta_us=None, clock_interval_halfwidth_us=None, estimated_host_sample_ns=None)
    return event, frame


def trace():
    rows = [dict(event='opened', generation=1, ms=0)]
    for sid in (1, 2):
        rows.extend(rx(Frame(HELLO, 0, 0, 0, struct.pack('<HHI', 1, 11, 5))))
        rows.append(dict(event='tx_frame', generation=sid, ms=10, hex=Frame(SET_SESSION, 0, sid, 10).encode().hex()))
        rows.extend(rx(Frame(ACK, 0, sid, 10, struct.pack('<BBI', SET_SESSION, 0, 0))))
        rows.extend(rx(Frame(SENSOR_INFO, 1, sid, 10, struct.pack('<HHBBBB', 1, 100, 0, 0, 2, 0))))
        rows.append(dict(event='sensor_info', generation=sid, session_id=sid, sensor_kind=1,
                         requested_odr_hz=100, accel_range=0, gyro_range=0, timestamp_kind=2,
                         coordinate_frame=0))
        rows.append(dict(event='handshake_ok', generation=sid, session_id=sid, ms=11))
        e, frame = sample(0, sid=sid)
        rows.extend(rx(frame))
        rows.append(e)
    rows.append(dict(event='summary', opens=1, disconnects=0, handshakes=2, rx_frames=8,
                     time_pairs_accepted=0, time_pairs_rejected=0, time_timeouts=0, imu_samples=2,
                     metadata_frames=2, scale_known_samples=2, valid_samples=0, clipped_samples=0,
                     sample_index_gaps=0, clock_estimated_samples=0))
    return rows


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.s = Session(1)
        self.s.metadata((1, 100, 0, 0, 2, 0))

    def test_separate_generations_and_no_identifiers(self):
        data = read(trace())
        self.assertEqual([s['first_index'] for s in data['sessions']], [0, 0])
        self.assertEqual(data['totals']['valid_samples'], 0)
        self.assertEqual(data['totals']['known_bias_samples'], 2)
        self.assertEqual(data['totals']['producer_valid_samples'], 2)
        self.assertEqual(data['totals']['blocked_by_bias_alone_samples'], 2)
        self.assertNotIn('session_id', json.dumps(data))
        self.assertIsNone(data['sessions'][0]['sensor_interval']['max_us'])

    def test_no_summary_or_stale_session(self):
        rows = trace()
        with self.assertRaisesRegex(ValueError, 'summary'):
            read(rows[:-1])
        rows[-2]['generation'] = 1
        with self.assertRaisesRegex(ValueError, 'stale IMU'):
            read(rows)

    def test_wire_must_match_derived_fields(self):
        for k, value in [('quality_flags', 416), ('sample_index', 2), ('raw_axes', [1]*6),
                         ('sensor_time_us', 0), ('wire_flags', 0), ('scale_known', False),
                         ('timestamp_kind', 1), ('valid', 0)]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                rows = trace()
                rows[-2][k] = value
                read(rows)
        rows = trace()
        rows[-1]['clipped_samples'] = 2
        with self.assertRaisesRegex(ValueError, 'clipped_samples'):
            read(rows)

    def test_bias_policy_detects_consistent_but_wrong_host_choice(self):
        rows = trace()
        self.assertEqual(read(rows, 1)['expected_known_bias'], 1)
        for e in rows:
            if e['event'] == 'imu_sample':
                e.update(quality_flags=128, valid=True)
        rows[-1]['valid_samples'] = 2
        self.assertEqual(read(rows, 0)['totals']['valid_samples'], 2)
        with self.assertRaisesRegex(ValueError, 'unexpected known bias policy'):
            read(rows, 1)
        rows[-2].update(quality_flags=384, valid=False)
        rows[-1]['valid_samples'] = 1
        with self.assertRaisesRegex(ValueError, 'policy changed'):
            read(rows)

    def test_nominal_si_and_python_type_confusion(self):
        for k, value in [('accel_mps2', [0, 0, 1]), ('gyro_rads', [0, 0, False]),
                         ('gyro_rads', [0, 0, float('nan')]), ('gyro_rads', None),
                         ('accel_mps2', []), ('coordinate_frame', False), ('wire_flags', True)]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                rows = trace()
                rows[-2][k] = value
                read(rows)
        e, frame = sample(0, quality=385)
        e['accel_mps2'] = [0, 0, 9.80665]
        with self.assertRaisesRegex(ValueError, 'without supported metadata'):
            Session(1).sample(e, frame)

    def test_nondefault_ranges_native_axes(self):
        s = Session(1)
        s.metadata((1, 100, 3, 2, 1, 0))
        e, frame = sample(1, axes=(-2048, 0, 2048, 328, -328, 0), wire=3)
        e.update(timestamp_kind=1, accel_mps2=[-9.80665, 0, 9.80665],
                 gyro_rads=[0.17453292519943295, -0.17453292519943295, 0])
        s.sample(e, frame)
        self.assertEqual(s.report()['raw_axis_counts']['gy']['mean'], -328)

    def test_metadata_must_belong_to_current_session(self):
        rows = trace()
        old = next(i for i, row in enumerate(rows) if row['event'] == 'sensor_info')
        rows[-1].update(metadata_frames=3, rx_frames=9)
        rows[-1:-1] = rows[old-2:old+1]
        with self.assertRaisesRegex(ValueError, 'wrong generation'):
            read(rows)

    def test_empty_samples_are_not_accepted_as_validation(self):
        rows = trace()
        rows = [row for row in rows if row['event'] != 'imu_sample']
        rows[-1].update(imu_samples=0, scale_known_samples=0)
        with self.assertRaisesRegex(ValueError, 'no IMU samples'):
            read(rows)

    def test_missing_sample_observer_reported_separately(self):
        rows = trace()
        del rows[-2]
        rows[-1].update(imu_samples=1, scale_known_samples=1)
        data = read(rows)
        self.assertEqual(data['totals']['unpublished_wire_imu'], 1)
        self.assertEqual(data['sessions'][-1]['raw_axis_counts'], {})

    def test_wrap_gap_and_clipped_axes_counted_once(self):
        self.s.sample(*sample(0xfffffffe, 1))
        self.s.sample(*sample(1, 10001, (32767, -32768, 0, 1, 2, 3), quality=384|32|512))
        r = self.s.report()
        self.assertEqual((r['clipped_samples'], r['index_wraps'], r['sample_index_gaps']), (1, 1, 2))
        self.assertEqual(sum(r['clipped_axes'].values()), 2)
        self.assertEqual(r['blocked_by_bias_alone_samples'], 1)
        self.assertEqual(r['raw_axis_counts']['ay'], dict(min=-32768, max=0, mean=-16384))
        self.assertEqual(r['sensor_interval']['p95_us'], 10000)
        self.assertEqual(r['host_rx_interval']['p95_us'], 10000)

    def test_ignore_gap_for_probe_valid_bit(self):
        self.s.sample(*sample(0, quality=128))
        self.s.sample(*sample(2, 10, quality=128|512))
        self.assertEqual(self.s.report()['valid_samples'], 2)

    def test_missing_metadata_and_persistent_conflict(self):
        session = Session(1)
        session.sample(*sample(0, quality=385))
        session.metadata((1, 100, 0, 0, 2, 0))
        session.metadata((1, 100, 1, 0, 2, 0))
        session.metadata((1, 100, 0, 0, 2, 0))
        session.sample(*sample(1, 15, quality=386))
        row = session.report()
        self.assertEqual(row['scale_known_samples'], 0)
        self.assertTrue(row['metadata_conflict'])
        self.assertEqual(row['quality_counts']['missing_metadata'], 1)
        self.assertEqual(row['quality_counts']['unsupported_metadata'], 1)

    def test_reserved_bits_and_drdy(self):
        self.s.sample(*sample(0, quality=128|4|8|16, wire=6))
        self.assertEqual(self.s.report()['valid_samples'], 0)
        self.assertEqual(self.s.report()['quality_counts']['timestamp_mismatch'], 1)

    def test_backwards_time_duplicate_index_and_half_range(self):
        self.s.sample(*sample(10, 1000))
        for i in (10, 9, 0x8000000a):
            with self.assertRaisesRegex(ValueError, 'index'):
                self.s.sample(*sample(i, 1000))
        with self.assertRaisesRegex(ValueError, 'regression'):
            self.s.sample(*sample(11, 999))

    def test_clock_selects_best_recent_and_expires(self):
        pairs = [dict(t1_us=t-5, t2_us=t-1, t3_us=t-1, t4_us=t, rtt_us=5)
                 for t in (50, 60, 70)]
        pairs[-1].update(t2_us=68, t3_us=68)
        s = dict(clock_theta_us=.5, clock_interval_halfwidth_us=2.5, estimated_host_sample_ns=73500)
        self.assertEqual(check_time(pairs, s, 74, 73000, True), -.5)
        for t in (69000, 3000050000):
            with self.assertRaisesRegex(ValueError, 'fresh pairs'):
                check_time(pairs, s, 74, t, True)
        with self.assertRaisesRegex(ValueError, 'estimate mismatch'):
            check_time(pairs, s, 74, 73000, False)
        pairs[0].update(t1_us=49, t2_us=50, t3_us=50, rtt_us=1)
        with self.assertRaisesRegex(ValueError, 'fresh pairs'):
            check_time(pairs, s, 74, 73000, True)


if __name__ == '__main__':
    unittest.main()
