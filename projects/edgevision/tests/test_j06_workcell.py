"""Independent, in-memory checks of the advisory workcell decision. No bus or decoder."""
from itertools import permutations
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from j06_workcell import assess


TRIAL = 'pick-2'
NOW = 1000
CONFIRMED = ('CONFIRMED', 'VISION_AND_OCCUPANCY')


def signals(rx_ms=NOW, generation=1):
    envelope = dict(trial=TRIAL, rx_ms=rx_ms, generation=generation)
    return [
        dict(envelope, state='READY', node_ready=True),
        dict(envelope, valid=True, reason='OK', presence=1, sample_counter=17,
             fault_code=0, exception_code=None),
        dict(envelope, status='COMPLETED'),
    ]


class WorkcellTest(unittest.TestCase):
    def test_valid_boundaries(self):
        for generation, counter, age in ((0, 65535, 0), (255, 0, 250)):
            with self.subTest(generation=generation, counter=counter, age=age):
                data = signals(NOW - age, generation)
                data[1]['sample_counter'] = counter
                self.assertEqual(assess(TRIAL, NOW, *data), CONFIRMED)
        self.assertEqual(assess(TRIAL, 0, *signals(0)), CONFIRMED)

    def test_invalid_context(self):
        for trial, now in (('', NOW), (None, NOW), (1, NOW), (TRIAL, -1), (TRIAL, True),
                           (TRIAL, 1000.0), (TRIAL, None)):
            with self.subTest(trial=trial, now=now):
                self.assertEqual(assess(trial, now, *signals()), ('HOLD', 'INVALID_CONTEXT'))

    def test_freshness_of_each_source(self):
        # Keep the other sources within 1 ms so skew cannot mask a freshness failure.
        for source in range(3):
            for now, other, bad in ((NOW, 750, 749), (NOW, NOW, NOW + 1), (0, 0, -1),
                                    (1, 1, True), (NOW, NOW, 1000.0), (NOW, NOW, None)):
                with self.subTest(source=source, bad=bad):
                    data = signals(other)
                    data[source]['rx_ms'] = bad
                    self.assertEqual(assess(TRIAL, now, *data), ('HOLD', 'STALE_OR_FUTURE'))

    def test_skew_across_all_sources(self):
        # Adjacent timestamps differ by at most 51 ms even when the full span fails.
        for span, expected in ((100, CONFIRMED), (101, ('HOLD', 'MISALIGNED'))):
            for times in permutations((800, 850, 800 + span)):
                with self.subTest(times=times):
                    data = signals()
                    for item, t in zip(data, times):
                        item['rx_ms'] = t
                    self.assertEqual(assess(TRIAL, NOW, *data), expected)

    def test_missing_or_malformed_snapshot(self):
        for source in range(3):
            for missing in (None, {}, [], 'READY'):
                with self.subTest(source=source, missing=missing):
                    data = signals()
                    data[source] = missing
                    self.assertEqual(assess(TRIAL, NOW, *data)[0], 'HOLD')

    def test_missing_required_field(self):
        for source, item in enumerate(signals()):
            for key in item.keys() - {'exception_code'}:
                with self.subTest(source=source, key=key):
                    data = signals()
                    del data[source][key]
                    self.assertEqual(assess(TRIAL, NOW, *data)[0], 'HOLD')

    def test_trial_binding(self):
        for source in range(3):
            with self.subTest(source=source):
                data = signals()
                data[source]['trial'] = 'pick-1'
                self.assertEqual(assess(TRIAL, NOW, *data), ('HOLD', 'UNRELATED_TRIAL'))

    def test_generation_cannot_mix_or_coerce(self):
        for source in range(3):
            for generation in (0, 2, True, 1.0, '1', None):
                with self.subTest(source=source, generation=generation):
                    data = signals()
                    data[source]['generation'] = generation
                    self.assertEqual(assess(TRIAL, NOW, *data), ('HOLD', 'DEVICE_RESTARTED'))
        for generation in (-1, 256):
            with self.subTest(generation=generation):
                self.assertEqual(assess(TRIAL, NOW, *signals(generation=generation)),
                                 ('HOLD', 'DEVICE_RESTARTED'))

    def test_node_readiness(self):
        for state, ready in (('OFFLINE', True), ('STALE', True), ('FAULT', True),
                             ('CONFIRMING', True), ('READY', False), ('READY', 1)):
            with self.subTest(state=state, ready=ready):
                data = signals()
                data[0].update(state=state, node_ready=ready)
                self.assertEqual(assess(TRIAL, NOW, *data), ('HOLD', 'NODE_NOT_READY'))

    def test_ready_summary_cannot_override_conflicting_can_payload(self):
        data = signals()
        accepted = dict(seq=7, generation=1, status=1, fault=0, tick_ms=500)
        data[0]['last_accepted'] = accepted
        self.assertEqual(assess(TRIAL, NOW, *data), CONFIRMED)
        for change in (dict(generation=0), dict(status=2, fault=9), dict(status=0)):
            with self.subTest(change=change):
                data[0]['last_accepted'] = {**accepted, **change}
                self.assertEqual(assess(TRIAL, NOW, *data)[0], 'HOLD')

    def test_invalid_sensor_even_with_completed_vision(self):
        invalid = {
            'valid': (False, 1),
            'reason': ('TIMEOUT', 'DUPLICATE_COUNTER', 'OLD_COUNTER', 'BAD_CRC', 'SENSOR_FAULT'),
            'fault_code': (9, False, 0.0, None),
            'exception_code': (2,),
            'presence': (-1, 2, True, 1.0, None),
            'sample_counter': (-1, 65536, True, 17.0, None),
        }
        for field, values in invalid.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    data = signals()
                    data[1][field] = value
                    self.assertEqual(assess(TRIAL, NOW, *data), ('HOLD', 'INVALID_SENSOR'))

    def test_occupancy_alone_cannot_confirm(self):
        data = signals()
        for status in ('UNKNOWN', 'IN_PROGRESS', None):
            with self.subTest(status=status):
                data[2]['status'] = status
                self.assertEqual(assess(TRIAL, NOW, *data), ('HOLD', 'VISUAL_UNCERTAIN'))
        data[2]['status'] = 'NOT_COMPLETED'
        self.assertEqual(assess(TRIAL, NOW, *data), ('NOT_COMPLETED', 'VISUAL_FAILURE'))

    def test_vision_alone_cannot_confirm(self):
        data = signals()
        data[1]['presence'] = 0
        self.assertEqual(assess(TRIAL, NOW, *data), ('HOLD', 'OCCUPANCY_CONFLICT'))

    def test_cancellation_is_trial_scoped_and_survives_link_loss(self):
        data = signals()
        data[0].update(state='OFFLINE', node_ready=False, rx_ms=0)
        data[1].update(valid=False, reason='TIMEOUT')
        data[2]['status'] = 'CANCELLED'
        self.assertEqual(assess(TRIAL, NOW, *data), ('CANCELLED', 'OPERATOR_CANCELLED'))
        data[2]['trial'] = 'pick-1'
        self.assertEqual(assess(TRIAL, NOW, *data), ('HOLD', 'UNRELATED_TRIAL'))


if __name__ == '__main__':
    unittest.main()
