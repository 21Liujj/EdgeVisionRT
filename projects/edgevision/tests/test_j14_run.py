"""Offline J14 evidence and gating tests. No camera, GPU, ROS or serial access."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import j11_replay
import j14_run as run
import j14_soak as soak


class Workspace(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)


class IntegrityTest(Workspace):
    def setUp(self):
        super().setUp()
        vision = self.root / 'vision'
        j11_replay.fixture(vision, 'correct')
        self.tracks = vision / 'tracks.jsonl'
        self.clear = self.root / 'clearance.json'
        self.clear.write_bytes((vision / 'clearance.json').read_bytes())
        decision = j11_replay.run(self.tracks, self.clear, self.root / 'task')
        n = len(self.tracks.read_bytes().splitlines())
        run.write(vision / 'summary.json', dict(accepted=n, frames_in=n))
        self.manifest = dict(schema=1, mode='OFFLINE_REPLAY', state='COMPLETE', frames=n,
                             events=len((vision / 'events.jsonl').read_bytes().splitlines()),
                             task={k: decision[k] for k in ('status', 'reason')},
                             device_alignment='INDEPENDENT_LOG_ONLY', files=run.artifacts(self.root))
        self.save()

    def save(self):
        (self.root / 'manifest.json').write_text(json.dumps(self.manifest), encoding='utf-8')

    def test_complete_run_keeps_unknown_decision(self):
        verified = run.verify(self.root)
        self.assertEqual(verified['task']['status'], 'UNKNOWN')
        self.assertEqual(verified['task']['reason'], 'MISSING_TASK_EVIDENCE')
        self.assertNotIn('manifest.json', verified['files'])

    def test_modified_removed_or_extra_artifact(self):
        original = self.tracks.read_bytes()
        self.tracks.write_bytes(original + b'\n')
        with self.assertRaisesRegex(ValueError, 'output mismatch'):
            run.verify(self.root)
        self.tracks.unlink()
        with self.assertRaisesRegex(ValueError, 'output mismatch'):
            run.verify(self.root)
        self.tracks.write_bytes(original)
        (self.root / 'extra.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'output mismatch'):
            run.verify(self.root)

    def test_new_outer_hash_cannot_rebind_downstream_evidence(self):
        for path in (self.tracks, self.clear):
            original = path.read_bytes()
            path.write_bytes(original + b'\n')
            self.manifest['files'] = run.artifacts(self.root)
            self.save()
            with self.subTest(path=path.name), self.assertRaisesRegex(ValueError, 'binding mismatch'):
                run.verify(self.root)
            path.write_bytes(original)

    def test_manifest_claims(self):
        original = self.manifest
        for change in (dict(state='FAILED'), dict(schema=2), dict(frames=original['frames'] + 1),
                       dict(events=4444), dict(schema=True), dict(mode='LIVE'),
                       dict(task=dict(status='COMPLETED', reason='UNSUPPORTED'))):
            self.manifest = dict(original, **change)
            self.save()
            with self.subTest(change=change), self.assertRaises(ValueError):
                run.verify(self.root)

    def test_partial_cache_stops_before_judgment(self):
        args = SimpleNamespace(cache=self.tracks, images=None, dedup=False, out=self.root / 'failed')

        def rejected(*_args, **_kwargs):
            vision = args.out / 'vision'
            vision.mkdir()
            run.write(vision / 'summary.json', dict(accepted=1, frames_in=2))
            return SimpleNamespace(returncode=0)

        with patch.object(run.subprocess, 'run', side_effect=rejected) as stage:
            with self.assertRaisesRegex(ValueError, 'missing or rejected'):
                run.run(args)
            stage.assert_called_once()
        self.assertEqual(run.read(args.out / 'manifest.json')['state'], 'FAILED')
        with self.assertRaises(ValueError):
            run.verify(args.out)

    def test_mcap_checks_each_topic_and_mode(self):
        counts = dict(perception=7, events=2, decision=1)
        report = dict(counts=counts, mode='verify', storage='mcap', total=10, is_replay=True)
        run.verify_bag(report, 7, 2)
        for change in (dict(storage='sqlite3'), dict(is_replay=False), dict(mode='record'),
                       dict(total=9), dict(counts=dict(counts, perception=6, events=3)),
                       dict(counts=dict(counts, decision=0)), dict(counts=dict(counts, decision=True)),
                       dict(counts=dict(counts, unexpected=1))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                run.verify_bag(dict(report, **change), 7, 2)


class GroundingTest(Workspace):
    def setUp(self):
        super().setUp()
        image = self.root / 'sample'
        image.write_bytes(b'synthetic data')
        candidate = dict(track_id=7, visible=True, confirmed=True, identity='known',
                         conflicted=False, box=[1, 2, 30, 40])
        tracks = [candidate] + [dict(candidate, track_id=i, **change) for i, change in enumerate(
            [dict(visible=False), dict(confirmed=False), dict(identity='unknown'), dict(conflicted=True)], 1)]
        self.binding = run.ground_manifest(dict(session='clip', generation=1, frame_id=11, tracks=tracks),
                                           image, 1000)
        self.request = dict(session='clip', generation=1, first_frame=11, query='cup',
                            target_candidates=[], cancelled=False)
        self.result = dict(reason='MODEL_SELECTION', exit_code=0, selection=7, query='cup',
                           binding={k: v for k, v in self.binding.items() if k != 'candidates'})

    def resolve(self, at=1001, instruction=None, result=None):
        with patch.object(run.time, 'time_ns', return_value=at * 1_000_000):
            return run.decide_instruction(dict(self.request, **(instruction or {})),
                                          dict(self.result, **(result or {})), self.binding)

    def test_candidate_filter_and_expiry_boundary(self):
        self.assertEqual([x['track_id'] for x in self.binding['candidates']], [7])
        self.assertEqual(self.binding['expires_unix_ms'], 181000)
        self.assertEqual(self.resolve(180999)['target_candidates'], [7])
        self.assertEqual(self.resolve(181000), self.request)
        self.assertEqual(self.request['target_candidates'], [])

    def test_cancelled_or_manual_target_never_replaced(self):
        for change in (dict(cancelled=True), dict(target_candidates=[9]), dict(target_candidates=[7, 9]),
                       dict(session='previous'), dict(first_frame=12), dict(generation=2), dict(query='bottle')):
            with self.subTest(change=change):
                self.assertEqual(self.resolve(instruction=change), dict(self.request, **change))

    def test_unknown_stale_or_unbound_model_output(self):
        for query in (None, '', '   '):
            self.assertEqual(self.resolve(instruction=dict(query=query),
                                          result=dict(query=query))['target_candidates'], [])
        self.assertEqual(self.resolve(instruction=dict(generation=True))['target_candidates'], [])
        for change in (dict(selection='UNKNOWN'), dict(selection=True), dict(selection=99),
                       dict(exit_code=False), dict(binding=dict(self.result['binding'], generation=True)),
                       dict(exit_code=2), dict(reason='EXPIRED'), dict(binding=None),
                       dict(binding=dict(self.result['binding'], image_sha256='0' * 64)),
                       dict(binding=dict(self.result['binding'], frame_id=12))):
            with self.subTest(change=change):
                self.assertEqual(self.resolve(result=change), self.request)


class SoakTest(Workspace):
    def setUp(self):
        super().setUp()
        self.cache = self.root / 'frames.jsonl'
        self.cache.write_bytes(b'{"frame_id":1}\n{"frame_id":2}\n')

    def test_digest_covers_both_geometries_and_diagnostics(self):
        def replay(geometry='mask', diagnostic='WARN'):
            fusion = SimpleNamespace(step=lambda row: (row, [{'geometry': geometry}], [diagnostic]))
            with patch.object(soak.time, 'monotonic_ns', side_effect=[1000000, 2000000, 3000000, 5000000]):
                return soak.replay_once(self.cache, 0, fusion)
        row = replay()
        self.assertEqual((row['frames'], row['events'], row['diagnostics']), (2, 2, 2))
        self.assertEqual((row['fusion_p95_ms'], row['max_gap_ms']), (2, 3))
        self.assertEqual(row['sha256'], replay()['sha256'])
        self.assertNotEqual(row['sha256'], replay('box')['sha256'])
        self.assertNotEqual(row['sha256'], replay(diagnostic='OTHER')['sha256'])

    def test_empty_rejected_and_nonfinite_outputs_fail(self):
        for result in (None, dict(score=float('nan'))):
            with self.assertRaises(ValueError):
                soak.replay_once(self.cache, None, SimpleNamespace(step=lambda _: (result, [], [])))
        self.cache.write_bytes(b'')
        with self.assertRaises(ValueError):
            soak.replay_once(self.cache, None, None)

    def test_repeatability_needs_two_identical_passes(self):
        for name, times, outputs, status in (
                ('short', [0, 0, 2, 2, 2], [1], 'FAIL'),
                ('changed', [0, 0, .2, .3, .4, 2], [1, 2], 'FAIL'),
                ('stable', [0, 0, .2, .3, .4, 2, 2], [1, 1], 'REPLAY_MATCH')):
            out = self.root / name
            results = iter(outputs)

            def fusion():
                version = next(results)
                return SimpleNamespace(step=lambda row: (dict(row, version=version), [], []))

            with self.subTest(name=name), patch.dict(sys.modules, j05_pipeline=SimpleNamespace(Fusion=fusion)), \
                    patch.object(soak.time, 'monotonic', side_effect=times), redirect_stdout(io.StringIO()):
                if status == 'FAIL':
                    with self.assertRaises(ValueError):
                        soak.run(self.cache, 1, out)
                else:
                    soak.run(self.cache, 1, out)
                report = run.read(out / 'summary.json')
                self.assertEqual(report['status'], status)
                self.assertFalse(report['live'] or report['gpu'])
                self.assertEqual(len((out / 'windows.jsonl').read_bytes().splitlines()), len(outputs))


if __name__ == '__main__':
    unittest.main()
