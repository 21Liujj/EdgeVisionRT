import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, call

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'agent'))
from edgevision_agent import diag_mcp as mcp


def request(rid, method, **params):
    msg = dict(jsonrpc='2.0', method=method, id=rid)
    if params:
        msg['params'] = params
    return msg


INIT = request(0, 'initialize', protocolVersion='2025-06-18', capabilities={},
               clientInfo={'name': 'fixture', 'version': '1'})
READY = dict(jsonrpc='2.0', method='notifications/initialized')


def line(value):
    return json.dumps(value, ensure_ascii=False).encode('utf-8') + b'\n'


class DiagnosticMCP(unittest.TestCase):
    def setUp(self):
        self.backend = Mock(return_value={'状态': '正常\n第二行'})

    def exchange(self, *messages):
        stream = io.BytesIO(b''.join(m if isinstance(m, bytes) else line(m) for m in messages))
        out = io.BytesIO()
        out.flush = Mock()
        mcp.serve(self.backend, stream, out)
        *records, tail = out.getvalue().split(b'\n')
        self.assertEqual(tail, b'')
        self.assertEqual(out.flush.call_count, len(records))
        replies = [json.loads(record.decode('utf-8')) for record in records]
        for reply in replies:
            self.assertEqual(reply['jsonrpc'], '2.0')
            self.assertIn('id', reply)
            self.assertNotEqual('result' in reply, 'error' in reply)
        return replies

    def test_handshake_discovery_and_calls(self):
        query = '轨' * 160
        replies = self.exchange(
            INIT, READY, request(1, 'ping'), request(2, 'tools/list'),
            request(3, 'tools/call', name='get_status', _meta={'progressToken': 'p'}),
            request(4, 'tools/call', name='get_experiment', arguments={}),
            request('search', 'tools/call', name='search_docs', arguments={'query': query}))
        self.assertEqual([r['id'] for r in replies], [0, 1, 2, 3, 4, 'search'])
        self.assertEqual(replies[0]['result']['protocolVersion'], '2025-06-18')
        self.assertEqual(set(replies[0]['result']['capabilities']), {'tools'})
        self.assertEqual(replies[1]['result'], {})
        tools = replies[2]['result']['tools']
        self.assertCountEqual([t['name'] for t in tools], ['get_status', 'get_experiment', 'search_docs'])
        for tool in tools:
            self.assertTrue(tool['annotations']['readOnlyHint'])
            schema = tool['inputSchema']
            self.assertFalse(schema['additionalProperties'])
            expected = ['query'] if tool['name'] == 'search_docs' else []
            self.assertEqual(schema['required'], expected)
            self.assertEqual(list(schema['properties']), expected)
        self.assertEqual(self.backend.call_args_list, [
            call('get_status', {}), call('get_experiment', {}), call('search_docs', {'query': query})])
        for reply in replies[3:]:
            result = reply['result']
            self.assertFalse(result['isError'])
            self.assertEqual(result['structuredContent'], self.backend.return_value)
            self.assertEqual(json.loads(result['content'][0]['text']), self.backend.return_value)

    def test_lifecycle_and_replayed_requests(self):
        other = dict(INIT, params=dict(INIT['params'], protocolVersion='2025-11-25'))
        status = request(8, 'tools/call', name='get_status')
        notification = dict(status)
        del notification['id']
        replies = self.exchange(
            READY, request(1, 'ping'), request(2, 'tools/list'), other,
            dict(READY, params={'extra': 1}), dict(status, id=3), READY,
            notification, dict(INIT, id=4), request(5, 'resources/list'), status, status)
        self.assertEqual([r['id'] for r in replies], [1, 2, 0, 3, 4, 5, 8, 8])
        self.assertEqual(replies[0]['result'], {})
        self.assertEqual(replies[2]['result']['protocolVersion'], '2025-06-18')
        self.assertEqual([r['error']['code'] for r in replies if 'error' in r],
                         [-32002, -32002, -32600, -32601, -32600])
        self.backend.assert_called_once_with('get_status', {})

    def test_reject_unknown_or_invalid_arguments(self):
        bad = [
            {}, {'name': 'run_command', 'arguments': {'cmd': 'x'}}, {'name': []},
            {'name': 'get_status', 'arguments': []}, {'name': 'get_status', 'arguments': None},
            {'name': 'get_status', 'path': 'x'}, {'name': 'get_experiment', 'arguments': {'id': 'x'}},
            {'name': 'search_docs'}, {'name': 'search_docs', 'arguments': {'query': 'x', 'file': 'x'}},
            *[{'name': 'search_docs', 'arguments': {'query': value}}
              for value in ('', ' \n\t', 'x' * 161, 'x\0', None, True, 1, [], {})],
        ]
        messages = [request(i, 'tools/call', **params) for i, params in enumerate(bad, 1)]
        messages.extend([request(90, 'tools/list', cursor='x'), request(91, 'ping', extra=1),
                         dict(request(92, 'tools/list'), params=None)])
        replies = self.exchange(INIT, READY, *messages)[1:]
        self.assertEqual([r['error']['code'] for r in replies], [-32602] * len(messages))
        self.backend.assert_not_called()

    def test_invalid_envelopes_and_initialization(self):
        invalid = [[], {}, dict(INIT, other=1), dict(INIT, jsonrpc='1.0')]
        invalid.extend(dict(INIT, id=value) for value in (None, False, 1.2, [], 'x' * 257))
        replies = self.exchange(*invalid, request(1, 'initialize'),
                                dict(INIT, id=2, params=dict(INIT['params'], capabilities=[])),
                                dict(INIT, id=3, params=dict(INIT['params'], other=True)), INIT)
        self.assertEqual([r['error']['code'] for r in replies[:-1]],
                         [-32600] * len(invalid) + [-32602] * 3)
        self.assertIn('result', replies[-1])
        self.backend.assert_not_called()

    def test_malformed_lines_and_oversized_tail_recovery(self):
        status = line(request(1, 'tools/call', name='get_status'))
        malformed = [
            b'{\n', b'"\xff"\n', b'"\\ud800"\n', b'NaN\n', b'1e999\n',
            status.replace(b'"get_status"', b'"bad","name":"get_status"'),
            b' ' * (mcp.MAX_LINE + 1) + status,
        ]
        replies = self.exchange(INIT, READY, *malformed, request(2, 'ping'), status.rstrip())[1:]
        self.assertEqual([r['error']['code'] for r in replies[:-2]], [-32700] * len(malformed))
        self.assertEqual(replies[-2]['result'], {})
        self.assertEqual(replies[-1]['error']['code'], -32700)
        self.backend.assert_not_called()

    def test_excessive_nesting_cannot_block_next_request(self):
        # Some Python versions parse this array, others hit the decoder recursion limit.
        invalid, ping = self.exchange(b'[' * 1500 + b']' * 1500 + b'\n', request(2, 'ping'))
        self.assertIn(invalid['error']['code'], (-32700, -32600))
        self.assertEqual(ping['result'], {})
        self.backend.assert_not_called()

    def test_tool_errors_redaction_and_recovery(self):
        outcomes = [ValueError('secret path'), RuntimeError('secret exception'), [],
                    {'value': float('nan')}, {'value': 'x' * mcp.MAX_REPLY}, {'ok': True}]
        self.backend.side_effect = outcomes
        replies = self.exchange(INIT, READY, *[
            request(i, 'tools/call', name='get_status') for i in range(1, len(outcomes) + 1)])[1:]
        self.assertNotIn('secret', str(replies))
        self.assertTrue(replies[0]['result']['isError'])
        self.assertEqual([r['error']['code'] for r in replies[1:-1]], [-32603] * 4)
        self.assertEqual(replies[-1]['result']['structuredContent'], {'ok': True})


if __name__ == '__main__':
    unittest.main()
