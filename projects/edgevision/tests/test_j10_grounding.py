"""Contract tests with a CPU-only fixture child. These do not exercise the model."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import j10_grounding as g

IMAGE = b'\x89PNG\r\n\x1a\nfixture-only'
READY = dict(schema_version=1, model=g.MODEL, warmup_ok=True)
REPLY = dict(schema_version=1, model=g.MODEL, request_id='req', success=True, text='7',
             finish_reason='stop', generated_tokens=1, input_tokens=32, started_mono_ns=10, finished_mono_ns=20)


def manifest():
    return dict(session='s1', generation=2, frame_id=3, image_sha256=g.digest(IMAGE),
                expires_unix_ms=2000, candidates=[dict(track_id=7, box=[3, 2, 15, 12])])


class InputTest(unittest.TestCase):
    def test_binding(self):
        self.assertEqual(g.validate(manifest(), IMAGE, 123), [7])
        for key, val in [('image_sha256', 'bad'), ('session', ''), ('generation', True),
                         ('frame_id', -1), ('generation', 1.1), ('expires_unix_ms', 123),
                         ('candidates', []), ('candidates', manifest()['candidates'] * 2)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                g.validate(manifest() | {key: val}, IMAGE, 123)

    def test_bad_ids_and_boxes(self):
        for fields in [dict(track_id=x) for x in (True, -1, 0, '7', 1.5)] + [
                dict(generation=2), dict(box=[0, 1, 0, 3]), dict(box=[1, -1, 2, 3]),
                dict(box=[1, 2, float('nan'), 3]), dict(box=[1, 3, 2, 1])]:
            record = manifest()
            record['candidates'][0].update(fields)
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                g.validate(record, IMAGE, 123)

    def test_unambiguous_json(self):
        for raw in (b'{"a":2,"a":3}', b'{"a":NaN}', b'{"a":Infinity}'):
            with self.assertRaises(ValueError):
                g.parse_json(raw)


class ProtocolTest(unittest.TestCase):
    def test_valid_or_unknown(self):
        self.assertEqual(g.parse_reply(READY, REPLY, 'req', [7, 8]), 7)
        self.assertIsNone(g.parse_reply(READY, REPLY | {'text': ' UNKNOWN\n'}, 'req', [7]))

    def test_native_eos_and_singleton(self):
        reply = REPLY | {'finish_reason': 'end-of-sequence'}
        for text in ('1', '[1]', '[ 1 ]'):
            self.assertEqual(g.parse_reply(READY, reply | {'text': text}, 'req', [1]), 1)
        self.assertIsNone(g.parse_reply(READY, reply | {'text': 'UNKNOWN'}, 'req', [1]))
        for text in ('[1.0]', '[true]', '["1"]', '[-1]', '[2]', '[1,1]', '[1,2]', '[]', '[[1]]',
                     '[1] extra', '[UNKNOWN]', '[01]', '[1,]'):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, 'INVALID_SELECTION'):
                g.parse_reply(READY, reply | {'text': text}, 'req', [1])

    def test_unsafe_answers(self):
        for text in ('8', '７', '7,8', 'ID 7', '07', '7.0', '{"track_id":7}', 'unknown', '7\nOK', None):
            with self.subTest(text=text), self.assertRaises(ValueError):
                g.parse_reply(READY, REPLY | {'text': text}, 'req', [7])

    def test_bad_binding_failure_or_truncation(self):
        for fields in [dict(request_id='other'), dict(model='wrong'), dict(schema_version=True),
                       dict(success=False), dict(generated_tokens=g.MAX_TOKENS),
                       dict(finish_reason='length'), dict(finished_mono_ns=1)]:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                g.parse_reply(READY, REPLY | fields, 'req', [7])
        with self.assertRaisesRegex(ValueError, 'NOT_READY'):
            g.parse_reply(READY | {'warmup_ok': False}, REPLY, 'req', [7])

    def test_bad_order_or_duplicate(self):
        ready = 'EDGEVISION_VLM_READY ' + json.dumps(READY) + '\n'
        result = 'EDGEVISION_VLM_RESULT ' + json.dumps(REPLY) + '\n'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'bridge.log'
            for content in (result, ready, result + ready, ready + result * 2):
                path.write_text(content, encoding='utf-8')
                with self.assertRaises(ValueError):
                    g.parse_log(path)

    def test_owned_child_deadline(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out / 'request.jsonl').write_text('{}\n')
            report = {}
            with self.assertRaisesRegex(ValueError, 'DEADLINE'):
                g.run_bridge([sys.executable, '-B', '-c', 'import time; time.sleep(30)'],
                             out / 'stub', out, time.monotonic_ns() + 200_000_000, report)
            self.assertTrue(report['timed_out'])
            self.assertIsNotNone(report['child_exit_code'])


class CliTest(unittest.TestCase):
    def invoke(self, root, data, expected, mutate=False):
        (root / 'frame.png').write_bytes(IMAGE)
        src = root / 'frame.json'
        src.write_text(json.dumps(data))
        out = root / 'run'
        argv = ['j10_grounding', '--query', 'blue bottle', '--binary', __file__,
                '--llm', str(root), '--visual', str(root), '--plugin', str(src),
                '--image', str(root / 'frame.png'), '--manifest', str(src), '--out', str(out),
                '--numbered', '--expect', *expected]
        popen = subprocess.Popen

        def fixture(command, **kwargs):
            if mutate:
                src.write_text(json.dumps(data | {'generation': 3}))
            script = f"""
import json, sys, time
req = json.load(sys.stdin)
print('EDGEVISION_VLM_READY', json.dumps({READY!r}))
reply = {REPLY!r}
reply.update(request_id=req['request_id'], started_mono_ns=time.monotonic_ns(), finished_mono_ns=time.monotonic_ns())
print('EDGEVISION_VLM_RESULT', json.dumps(reply))
"""
            return popen([sys.executable, '-B', '-c', script], **kwargs)

        with patch.object(sys, 'argv', argv), patch.object(g.subprocess, 'Popen', side_effect=fixture) as child, \
                contextlib.redirect_stdout(io.StringIO()):
            rc = g.main()
        result = json.loads((out / 'result.json').read_text(encoding='utf-8'))
        self.assertEqual(rc, result['exit_code'])
        self.assertEqual(result['task_decision'], 'UNKNOWN')
        return result, child.call_count

    def test_one_request_and_no_task_completion(self):
        with tempfile.TemporaryDirectory() as folder:
            data = manifest() | dict(expires_unix_ms=time.time_ns() // 10**6 + 30000)
            result, calls = self.invoke(Path(folder), data, ['s1', '2', '3'])
            self.assertEqual((calls, result['selection'], result['exit_code']), (1, 7, 0))

    def test_dropped_when_generation_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            data = manifest() | dict(expires_unix_ms=time.time_ns() // 10**6 + 30000)
            result, calls = self.invoke(Path(folder), data, ['s1', '2', '3'], mutate=True)
            self.assertEqual((calls, result['selection'], result['reason']), (1, 'UNKNOWN', 'BINDING_CHANGED'))
            self.assertEqual(result['response']['text'], '7')

    def test_reject_before_launch(self):
        fresh = manifest() | dict(expires_unix_ms=time.time_ns() // 10**6 + 30000)
        for data, expected, reason in [(manifest(), ['s1', '2', '3'], 'EXPIRED'),
                                       (fresh, ['s1', '1', '3'], 'FRAME_MISMATCH'),
                                       (fresh | {'candidates': []}, ['s1', '2', '3'], 'NO_CANDIDATES')]:
            with tempfile.TemporaryDirectory() as folder:
                result, calls = self.invoke(Path(folder), data, expected)
                self.assertEqual((calls, result['selection'], result['reason']), (0, 'UNKNOWN', reason))


if __name__ == '__main__':
    unittest.main()
