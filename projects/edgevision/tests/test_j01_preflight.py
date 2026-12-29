"""Synthetic wrapper outputs. No camera, GPU, model or external package needed."""
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import j01_preflight as preflight

NS = preflight.NS


def lines(path, records):
    path.write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf8')


def telemetry(index):
    t = datetime(2026, 12, 29, 23, 59, 45) + timedelta(seconds=index)
    return (f'{t:%m-%d-%Y %H:%M:%S} RAM {3000+index}/7620MB SWAP 842/3810MB '
            'GR3D_FREQ 0% gpu@56.437C tj@56.437C VDD_IN 7712mW/7762mW\n')


class Preflight(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.run_dir = Path(folder.name)
        self.probe = self.run_dir/'probe'
        self.probe.mkdir()
        self.first = 11*NS
        self.stop = self.first + 65*NS + 1_000_000
        self.rows = [dict(host_dq_ns=self.first+i*NS-5_000_000, completed_mono_ns=self.first+i*NS,
                          generation=1, frame_id=i, sequence=i+3,
                          detections=[] if i % 2 else [dict(label='private_label')]) for i in range(66)]
        self.summary = dict(started_mono_ns=10*NS, stop_requested_mono_ns=self.stop, stop_ns=2_000_000,
                            dequeued=74, copied_frames=72, pool_drop=1, invalid_payloads=1, timeouts=0,
                            sequence_gaps=0, ready_drop=3, queue_aborted=1, queue_consumed=68,
                            submitted=67, completed_inferences=67, published_results=66, empty_results=34,
                            stale_or_stopped_results=1, discarded_before_submit=1, final_pool_busy=0,
                            format=dict(width=640, height=360, fourcc='YUYV', stride=1280, sizeimage=460800,
                                        interval_num=1, interval_den=30, driver_buffers=4, device='private_device'),
                            failure='')
        self.events = [dict(mono_ns=10*NS, event='capture_state', capture='RUNNING', model='READY'),
                       dict(mono_ns=self.stop+1_000_000, event='final', capture='IDLE', model='UNLOADED',
                            resources_live=False, capture_error='private_error')]
        self.health = ('mono_ns,capture,model,published_results,completed_inferences,stale_or_stopped_results\n'
                       f'{10*NS},RUNNING,READY,0,0,0\n{self.first+64*NS},RUNNING,READY,65,65,0\n')
        self.thermal = [telemetry(index) for index in range(68)]
        (self.run_dir/'exit_code').write_text('0\n')
        (self.run_dir/'context.txt').write_text('private_path\n')

    def audit(self):
        lines(self.probe/'events.jsonl', self.events)
        lines(self.probe/'detections.jsonl', self.rows)
        (self.probe/'summary.json').write_text(json.dumps(self.summary))
        (self.probe/'health.csv').write_text(self.health)
        (self.run_dir/'tegrastats.log').write_text(''.join(self.thermal))
        return preflight.audit(self.run_dir, 65)

    def test_half_open_minutes_after_budget_and_empty_stale_bounds(self):
        r = self.audit()
        self.assertEqual(r['status'], 'COMPLETE')
        self.assertEqual([m['n'] for m in r['minutes']], [60, 5])
        self.assertEqual(r['minutes'][1]['length_s'], 5)
        self.assertEqual(r['minutes'][1]['empty_results'], 2)
        self.assertEqual((r['in_budget'], r['after_budget'], r['steady']['n']), (65, 1, 55))
        self.assertEqual(r['longest_adjacent_result_gap_ms'], 1000)
        self.assertEqual(r['last_result_to_stop_ms'], 1)
        self.assertEqual(r['steady']['p95_ms'], 5)
        self.assertEqual(sum(abs(v) for v in r['counter_residuals'].values()), 0)
        self.assertNotIn('private_', json.dumps(r))
        self.assertNotIn(str(self.run_dir), json.dumps(r))
        self.assertEqual(len(r['source_sha256']), 2)

    def test_telemetry_crosses_midnight_without_aligning_to_camera(self):
        t = self.audit()['telemetry']
        self.assertEqual(t['span_s'], 67)
        self.assertEqual([b['samples'] for b in t['wall_minutes']], [60, 8])
        self.assertEqual(t['system_memory']['ram_mb']['delta_60s_mean'], 8)
        self.assertEqual(t['with_temperature_and_power'], 68)
        self.assertEqual(t['wall_minutes'][0]['vdd_in_mw']['mean'], 7712)

    def test_telemetry_gaps_and_partial_fields_are_visible(self):
        self.thermal[1] = self.thermal[1].split('VDD_IN')[0] + '\n'
        del self.thermal[4:7]
        r = self.audit()
        self.assertEqual(r['status'], 'COMPLETE_WITH_WARNINGS')
        self.assertEqual(r['telemetry']['missing_seconds'], 3)
        self.assertEqual(r['telemetry']['field_counts']['vdd_in_mw'], 64)
        self.assertEqual(r['telemetry']['max_spacing_s'], 4)
        self.thermal[2], self.thermal[3] = self.thermal[3], self.thermal[2]
        r = self.audit()
        self.assertEqual(r['status'], 'FAILED')
        self.assertIsNone(r['telemetry']['span_s'])

    def test_exit_interrupt_and_teardown(self):
        (self.run_dir/'exit_code').write_text('124')
        self.summary['failure'] = 'INTERRUPTED'
        self.events[-1]['resources_live'] = True
        (self.run_dir/'context.txt').write_text('WARNING: camera still held\n')
        r = self.audit()
        for error in ('EXTERNAL_TIMEOUT', 'INTERRUPTED', 'UNCLEAN_STOP', 'CAMERA_STILL_HELD'):
            self.assertIn(error, r['errors'])
        self.assertEqual(r['status'], 'FAILED')

    def test_missing_exit_or_final(self):
        (self.run_dir/'exit_code').unlink()
        r = self.audit()
        self.assertEqual(r['missing'], ['exit_code'])
        self.assertIn('MISSING_INPUT', r['errors'])
        (self.run_dir/'exit_code').write_text('0')
        self.events.pop()
        self.assertIn('NO_FINAL_EVENT', self.audit()['errors'])

    def test_summary_counter_residuals_not_just_probe_exit(self):
        for field in ('dequeued', 'copied_frames', 'queue_consumed', 'submitted',
                      'completed_inferences', 'published_results', 'final_pool_busy'):
            with self.subTest(field=field):
                self.summary[field] += 1
                self.assertIn('COUNTER_MISMATCH', self.audit()['errors'])
                self.summary[field] -= 1
        self.summary['empty_results'] = 35
        self.assertIn('EMPTY_RESULT_MISMATCH', self.audit()['errors'])

    def test_duplicate_and_generation_change(self):
        self.rows[10]['frame_id'] = 9
        self.rows[-1]['generation'] = 2
        r = self.audit()
        self.assertIn('J01_STATS_INTEGRITY', r['errors'])
        self.assertIn('MULTIPLE_GENERATIONS_COUNTER_SCOPE', r['errors'])

    def test_health_order_or_early_stop(self):
        self.summary['stop_requested_mono_ns'] -= 2_000_000
        self.rows.pop()
        self.health += f'{self.first+64*NS},RUNNING,READY,4,3,0\n'
        r = self.audit()
        self.assertIn('EARLY_STOP', r['errors'])
        self.assertIn('HEALTH_CLOCK_OR_EMPTY', r['errors'])
        self.assertIn('HEALTH_COUNTER_ORDER', r['errors'])

    def test_aggregate_longest_gap_crosses_minute_boundary(self):
        del self.rows[58:62]
        r = self.audit()
        self.assertEqual(r['longest_adjacent_result_gap_ms'], 5000)
        self.assertLess(max(m['longest_gap_ms'] for m in r['minutes']), 5000)

    def test_rejects_changed_input_and_no_samples(self):
        old = preflight.analyze
        def change(*args):
            data = old(*args)
            (self.run_dir/'exit_code').write_text('1')
            return data
        with patch.object(preflight, 'analyze', change):
            self.assertIn('INPUT_CHANGED', self.audit()['errors'])
        self.rows.clear()
        self.assertIn('NO_RESULTS', self.audit()['errors'])

    def test_malformed_private_error_is_not_copied(self):
        self.summary['failure'] = 'private_detail'
        self.summary['submitted'] = 'private_secret'
        r = self.audit()
        self.assertEqual(r['status'], 'FAILED')
        self.assertNotIn('private_', json.dumps(r))


if __name__ == '__main__':
    unittest.main()
