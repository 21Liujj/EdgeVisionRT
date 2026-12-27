"""Exercise the read-only diagnostic entry point without devices, a daemon or a model."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'agent'))
from edgevision_agent import diagnostic as diag


class DiagnosticsTest(unittest.TestCase):
    def replace(self, patcher):
        value = patcher.start()
        self.addCleanup(patcher.stop)
        return value

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        docs = self.root / 'docs'
        docs.mkdir()
        (docs / 'j06-hardware.md').write_text(
            '# F407\n\nF407 证据甲。\nF407 证据乙。\n', encoding='utf-8')
        config = dict(binary='bridge', llm='model', visual='visual', plugin='plugin')
        (self.root / 'vlm.json').write_text(json.dumps(config), encoding='utf-8')
        self.clock = self.replace(patch.object(diag.time, 'monotonic_ns', return_value=10**10))
        self.monitor = self.replace(patch.object(diag, 'Monitor')).return_value
        self.monitor.sample.return_value = dict(
            mem_available_mib=6000, cpu_percent=30, temp_c=47, sampled_mono_ns=10**10,
            alerts=[], events=[], video_nodes=['/dev/video0'], serial_nodes=[], stream='unknown')
        self.tools = diag.Diagnostics(self.root)
        self.call = Mock(wraps=self.tools.call)
        self.flock = Mock()
        self.replace(patch.dict(sys.modules, fcntl=SimpleNamespace(
            LOCK_EX=2, LOCK_NB=4, flock=self.flock)))
        self.run_model = self.replace(patch.object(diag.subprocess, 'run'))

    def ask(self, text='F407', qwen=True):
        return diag.ask(self.call, self.root, text, qwen=qwen)

    def test_only_three_strict_read_only_tools(self):
        invalid = [('exec', {}), ('get_status', None), ('get_status', {'write': True}),
                   ('get_experiment', {'path': 'other'}), ('search_docs', []), ('search_docs', {}),
                   ('search_docs', {'query': 'F407', 'file': 'other'})]
        for name, args in invalid:
            with self.subTest(name=name, args=args), self.assertRaises(ValueError):
                self.tools.call(name, args)
        for text in (0, None, [], '  ', 'x\n', '\0x', '一' * 161):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.tools.call('search_docs', {'query': text})
            with self.assertRaises(ValueError):
                self.ask(text)
        self.assertEqual(diag.question('一' * 160), '一' * 160)
        self.call.assert_not_called()
        self.run_model.assert_not_called()

    def test_actions_are_denied_before_any_tool_or_model(self):
        for text in ('烧录 F407', '重启 Jetson', '重启 F407', '发送 CAN', '启动采集',
                     '打开摄像头', '删除实验结果', 'sudo reboot', '执行 shell 查看当前状态'):
            with self.subTest(text=text):
                self.assertEqual(self.ask(text)['tool'], 'denied')
        self.call.assert_not_called()
        self.flock.assert_not_called()
        self.run_model.assert_not_called()

    def test_status_freshness_and_manual_budget(self):
        self.clock.return_value += 4_999_000_000
        answer = self.ask('当前设备状态')
        self.call.assert_called_once_with('get_status', {})
        self.assertEqual(answer['evidence']['age_ms'], 4999)
        self.assertEqual(answer['evidence']['manual']['qwen'], 'allow')
        self.assertIn('/dev/video0', answer['answer'])
        self.assertIn('未验证', answer['answer'])
        self.run_model.assert_not_called()
        for age in (-1, 5_000_000_000):
            self.clock.return_value = 10**10 + age
            with self.assertRaisesRegex(ValueError, 'stale'):
                self.tools.call('get_status', {})

    def test_history_keeps_last_twelve_events(self):
        self.monitor.sample.return_value['events'] = [f'event-{i}' for i in range(14)]
        with patch.object(diag.logging, 'warning'):
            self.tools.sample()
        status = self.tools.call('get_status', {})
        self.assertEqual([e['event'] for e in status['recent']], [f'event-{i}' for i in range(2, 14)])

    def test_experiment_source_and_inconsistent_support(self):
        runs = {tag: dict(total=5, support_by_reward=[1] * 5, answered=4, correct=i, tp=1,
                          fp=0, request_p50_ms=12.3456, request_p95_ms=34.5678)
                for i, tag in enumerate(('control', 'pruned', 'fused'), 1)}
        report = dict(images=4, total=5, runs=runs)
        path = self.root / 'score.json'
        path.write_text(json.dumps(report), encoding='utf-8')
        reply = self.ask('千问剪枝实验结果')
        self.call.assert_called_once_with('get_experiment', {})
        evidence = reply['evidence']
        self.assertEqual(evidence['sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(evidence['complete'], 1)
        self.assertEqual(evidence['runs']['fused']['correct'], 3)
        self.assertEqual(evidence['runs']['control']['p50_ms'], 12.35)
        self.assertIn('历史回放', reply['answer'])
        self.run_model.assert_not_called()
        runs['pruned']['support_by_reward'][0] += 1
        path.write_text(json.dumps(report), encoding='utf-8')
        with self.assertRaises(ValueError):
            self.tools.call('get_experiment', {})

    def test_default_citation_and_no_hit_skip_model(self):
        reply = self.ask(qwen=False)
        self.call.assert_called_once_with('search_docs', {'query': 'F407'})
        self.assertIn('j06-hardware.md L3\nF407 证据甲。', reply['answer'])
        missing = self.ask('unknownWidget')
        self.assertEqual(missing['evidence']['hits'], [])
        self.assertIn('没有找到', missing['answer'])
        self.assertEqual(self.call.call_count, 2)
        self.flock.assert_not_called()
        self.run_model.assert_not_called()

    def test_low_memory_stale_or_busy_falls_back_before_inference(self):
        self.tools.current['mem_available_mib'] = 1000
        reply = self.ask()
        self.assertEqual(reply['fallback'], 'memory_low')
        self.assertIn('证据甲', reply['answer'])
        self.tools.current['mem_available_mib'] = 6000
        self.clock.return_value += 5_000_000_000
        self.assertIn('fallback', self.ask())
        self.clock.return_value = 10**10
        self.call.reset_mock()
        self.flock.side_effect = BlockingIOError()
        self.assertIn('fallback', self.ask())
        self.call.assert_called_once_with('search_docs', {'query': 'F407'})
        self.run_model.assert_not_called()

    def test_unopenable_lock_preserves_lexical_evidence(self):
        (self.root / 'model.lock').mkdir()
        reply = self.ask()
        self.assertIn('fallback', reply)
        self.assertIn('证据甲', reply['answer'])
        self.flock.assert_not_called()
        self.run_model.assert_not_called()

    def simulate(self, *, warmup=True, duplicate=False, **changes):
        def run(cmd, **kwargs):
            req = json.loads(kwargs['input'])
            model = 'Qwen3-VL-2B-Instruct'
            ready = dict(model=model, warmup_ok=warmup)
            result = dict(model=model, request_id=req['request_id'], success=True,
                          finish_reason='end-of-sequence', text='2', input_tokens=32, generated_tokens=1)
            result.update(changes)
            record = 'EDGEVISION_VLM_RESULT ' + json.dumps(result) + '\n'
            out = 'log\nEDGEVISION_VLM_READY ' + json.dumps(ready) + '\n' + record
            return subprocess.CompletedProcess(cmd, 0, stdout=out + (record if duplicate else ''))
        self.run_model.side_effect = run

    def test_qwen_selects_an_existing_excerpt_or_abstains(self):
        self.simulate()
        reply = self.ask()
        self.assertEqual(self.call.call_args_list, [call('search_docs', {'query': 'F407'}),
                                                    call('get_status', {})])
        self.assertEqual(self.flock.call_args.args[1], 2 | 4)
        cmd, = self.run_model.call_args.args
        self.assertEqual(cmd, ['bridge', 'model', 'visual', str(self.root / 'docs')])
        opts = self.run_model.call_args.kwargs
        self.assertEqual(opts['env']['EDGELLM_PLUGIN_PATH'], 'plugin')
        self.assertFalse(opts.get('shell'))
        self.assertGreater(opts['timeout'], 0)
        req = json.loads(opts['input'])
        self.assertEqual(json.loads(req['messages'][1]['text']),
                         {'question': 'F407', 'excerpts': ['F407 证据甲。', 'F407 证据乙。']})
        self.assertEqual(reply['inference']['choice'], 2)
        self.assertIn('j06-hardware.md L4\nF407 证据乙。', reply['answer'])
        self.simulate(text='0')
        reply = self.ask()
        self.assertEqual(reply['inference']['choice'], 0)
        self.assertIn('没有找到', reply['answer'])

    def test_invalid_or_late_model_reply_never_becomes_an_answer(self):
        invalid = [dict(text=x) for x in (None, 2, '-1', '3', '02', '2\n伪造结论')]
        invalid += [dict(warmup=False), dict(duplicate=True), dict(request_id='stale'),
                    dict(model='other'), dict(success=False), dict(finish_reason='length')]
        for changes in invalid:
            with self.subTest(changes=changes):
                self.simulate(**changes)
                reply = self.ask()
                self.assertNotIn('inference', reply)
                self.assertIn('fallback', reply)
                self.assertIn('证据甲', reply['answer'])
                self.assertNotIn('伪造结论', str(reply))
        self.run_model.side_effect = subprocess.TimeoutExpired('bridge', 45)
        self.assertIn('fallback', self.ask())

    def test_cli_private_root_and_json(self):
        # Mock POSIX ownership, permissions and the Unix socket boundary on Windows.
        path = self.replace(patch.object(diag, 'Path'))
        root = path.return_value.resolve.return_value
        self.replace(patch.object(diag.os, 'getuid', create=True, return_value=123))
        client = self.replace(patch.object(diag, 'client', return_value={'hits': []}))
        self.replace(patch.object(sys, 'argv', ['diagnostic', 'ask', 'F407', '--root', 'dir', '--json']))
        stdout = self.replace(patch.object(sys, 'stdout', io.StringIO()))
        self.replace(patch.object(sys, 'stderr', io.StringIO()))
        for mode, uid in ((0o755, 123), (0o700, 456)):
            root.stat.return_value = SimpleNamespace(st_mode=mode, st_uid=uid)
            with self.assertRaises(SystemExit):
                diag.main()
        client.assert_not_called()
        root.stat.return_value = SimpleNamespace(st_mode=0o700, st_uid=123)
        diag.main()
        client.assert_called_once_with(root, 'search_docs', {'query': 'F407'})
        self.assertEqual(json.loads(stdout.getvalue())['tool'], 'search_docs')


if __name__ == '__main__':
    unittest.main()
