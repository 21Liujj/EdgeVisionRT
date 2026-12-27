"""Portable Modbus codec tests plus private PTY integration on Linux only."""
from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path
import queue
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import j06_modbus as m


class WireTest(unittest.TestCase):
    def test_vectors(self):
        self.assertEqual(m.crc16(b'123456789'), 0x4b37)
        self.assertEqual(m.REQUEST.hex(), '010400000003b00b')
        sample = m.validate(bytes.fromhex('0104060001fffe00000cb7'))
        self.assertEqual(sample, dict(reason='OK', valid=True, presence=1, sample_counter=65534,
                                      fault_code=0, exception_code=None))
        exc = m.validate(bytes.fromhex('018402c2c1'))
        self.assertEqual((exc['reason'], exc['exception_code']), ('EXCEPTION', 2))

    def test_malformed_and_timed_out(self):
        body = bytes.fromhex('0104060000000100003153')
        for raw in (b'', body[:-1], body + body, m.REQUEST, m.frame(b'\x01\x04\x00')):
            self.assertEqual(m.validate(raw)['reason'], 'BAD_LENGTH')
        for i in range(len(body)):
            corrupted = body[:i] + bytes([body[i] ^ 1]) + body[i+1:]
            self.assertEqual(m.validate(corrupted)['reason'], 'BAD_CRC')
        self.assertEqual(m.validate(body, timed_out=True)['reason'], 'TIMEOUT')

    def test_half_range(self):
        zero = bytes.fromhex('0104060001000000005d53')
        for prev, reason in [(0, 'DUPLICATE_COUNTER'), (1, 'OLD_COUNTER'), (32768, 'OLD_COUNTER'),
                             (32769, 'OK'), (65535, 'OK')]:
            self.assertEqual(m.validate(zero, prev)['reason'], reason)

    def test_protocol_rejects_writes(self):
        for func in (5, 6, 15, 16):
            write = m.frame(bytes([1, func, 0, 0, 0, 3]))
            with patch.object(m, 'receive', return_value=(write, [], False)), patch.object(m, 'send') as tx:
                with self.assertRaises(ValueError):
                    m.sensor(None, 'unused', b'', None)
                tx.assert_not_called()


class MemoryPair:
    """Portable queue stand-in to exercise scheduling. Never reported as a PTY."""
    @contextmanager
    def terminal(self):
        self.ends = [queue.Queue(), queue.Queue()]
        yield 0, 1

    def write(self, fd, data):
        for b in data:
            self.ends[1-fd].put(b)
        return len(data)

    def read(self, fd, size):
        return bytes([self.ends[fd].get_nowait()])

    def select(self, readers, _, __, timeout):
        q = self.ends[readers[0]]
        with q.not_empty:
            q.not_empty.wait_for(lambda: len(q.queue) > 0, timeout)
        return (readers if not q.empty() else [], [], [])


class TransactionTest(unittest.TestCase):
    def check_log(self, summary, log):
        rows = [json.loads(line) for line in log.splitlines()]
        self.assertEqual([r['tx_id'] for r in rows], list(range(1, 15)))
        self.assertEqual([r['reason'] for r in rows],
                         'OK BAD_CRC WRONG_UNIT WRONG_FUNCTION BAD_LENGTH EXCEPTION BAD_PRESENCE '
                         'OK OK DUPLICATE_COUNTER OLD_COUNTER SENSOR_FAULT TIMEOUT OK'.split())
        self.assertEqual([(r['presence'], r['sample_counter']) for r in rows if r['valid']],
                         [(1, 65534), (0, 65535), (1, 0), (1, 3)])
        self.assertEqual((summary['transactions'], summary['valid'], summary['invalid']), (14, 4, 10))
        self.assertEqual([r['pty_epoch'] for r in rows], [1] * 13 + [2])
        self.assertEqual(rows[11]['fault_code'], 9)
        self.assertEqual(rows[12]['response_hex'], '')
        self.assertEqual(rows[12]['late_hex'], '010406000000020000c153')
        self.assertGreaterEqual(rows[12]['end_ns'] - rows[12]['start_ns'], m.TIMEOUT_MS * 1_000_000)
        self.assertGreater(len(rows[0]['rx_chunks']), 1)
        for r in rows:
            self.assertEqual(r['request_hex'], '010400000003b00b')
            self.assertEqual(r['response_hex'], ''.join(r['rx_chunks']))
            self.assertLessEqual(r['start_ns'], r['end_ns'])
            if not r['valid']:
                self.assertIsNone(r['presence'])

    def test_memory_pair(self):
        pair = MemoryPair()
        log = io.StringIO()
        with patch.multiple(m, terminal=pair.terminal, os=pair, select=pair):
            report = m.exercise(log)
        self.check_log(report, log.getvalue())

    @unittest.skipUnless(sys.platform.startswith('linux'), 'requires two private Linux PTYs')
    def test_linux_pty(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work) / 'modbus'
            report = m.selftest(out)
            self.assertEqual(report['status'], 'PASS', report)
            self.assertEqual(json.loads((out / 'report.json').read_text()), report)
            raw = (out / 'events.jsonl').read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), report['events_sha256'])
            self.check_log(report, raw.decode())
            with self.assertRaises(FileExistsError):
                m.selftest(out)


if __name__ == '__main__':
    unittest.main()
