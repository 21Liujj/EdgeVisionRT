"""Socket-free guard and state tests. Linux vcan acceptance is a separate run."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import j06_socketcan as bench


def links():
    return [dict(ifname='lo', ifindex=1, link_type='loopback'),
            dict(ifname='vcan0', ifindex=2, link_type='can', flags=['UP'],
                 linkinfo=dict(info_kind='vcan'))]


class GuardTest(unittest.TestCase):
    def test_type_name_state_and_index_are_all_required(self):
        self.assertEqual(bench.check_links(links()), 2)
        for fields in (dict(ifname='can0'), dict(ifname='vcan1'), dict(ifindex=0),
                       dict(ifindex=True), dict(ifindex=-1), dict(flags=[]),
                       dict(linkinfo={}), dict(link_type='ether'),
                       dict(linkinfo={'info_kind': 'can'}), dict(linkinfo={'info_kind': 'vxcan'})):
            info = links()
            info[1].update(fields)
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                bench.check_links(info)
        with self.assertRaises(ValueError):
            bench.check_links(links() + [dict(ifname='can0', ifindex=3)])

    def test_namespace_check_precedes_link_inspection(self):
        with patch.object(bench, 'isolated_namespace', side_effect=ValueError('not isolated')), \
                patch.object(bench.subprocess, 'check_output') as run:
            with self.assertRaisesRegex(ValueError, 'not isolated'):
                bench.verified_link()
            run.assert_not_called()

    def test_binding_rechecks_identity(self):
        with patch.object(bench, 'verified_link', return_value={'ifindex': 3}), \
                patch.object(bench.ctypes, 'CDLL') as libc:
            with self.assertRaisesRegex(ValueError, 'changed before bind'):
                bench.bind_verified(Mock(), {'ifindex': 2})
            libc.assert_not_called()

    def test_blocked_never_opens_socket_or_overwrites(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work) / 'new'
            with patch.object(sys, 'argv', ['bench', 'selftest', '--out', str(out)]), \
                    patch.object(bench, 'verified_link', side_effect=ValueError('missing vcan')), \
                    patch.object(bench.socket, 'socket') as create, \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(bench.main(), 1)
                original = (out / 'report.json').read_bytes()
                self.assertEqual(json.loads(original)['status'], 'BLOCKED')
                with self.assertRaises(SystemExit):
                    bench.main()
                self.assertEqual((out / 'report.json').read_bytes(), original)
                create.assert_not_called()


class ExchangeTest(unittest.TestCase):
    def emulate(self, replace=None, unsolicited=False):
        # No CAN socket is created. Test only framing and the transition logic.
        tx, rx, log = Mock(), Mock(), io.StringIO()
        clock = [0]

        def wait(*args):
            clock[0] += round(args[-1] * 1e9)
            return ([rx] if unsolicited else [], [], [])

        def receive(size):
            wire = tx.send.call_args.args[0]
            return replace(wire) if replace else (wire, ('vcan0',))

        tx.send.side_effect = len
        rx.recvfrom.side_effect = receive
        with patch.object(bench.select, 'select', side_effect=wait), \
                patch.object(bench.time, 'monotonic_ns', side_effect=lambda: clock[0]):
            trace = bench.exchange(tx, rx, log)
        return trace, list(map(json.loads, log.getvalue().splitlines()))

    def test_replay_and_reconfirmation(self):
        trace, events = self.emulate()
        self.assertEqual([row['state'] for row in trace],
                         ['CONFIRMING', 'READY', 'STALE', 'OFFLINE', 'CONFIRMING', 'READY'])
        self.assertEqual([event['at_ms'] for event in events], [0, 100, 400, 1100, 1200, 1300])
        self.assertEqual([row['last_accepted']['seq'] for row in trace], [254, 255, 255, 255, 0, 1])
        self.assertEqual(trace, bench.hb.replay(events)['trace'])
        self.assertEqual(bench.CAN_FRAME.size, 16)

    def test_do_not_accept_wrong_peer_or_data(self):
        for replace in [lambda data: (data, ('can0',)), lambda data: (data[:-1], ('vcan0',)),
                        lambda data: (bytes(16), ('vcan0',))]:
            with self.assertRaisesRegex(ValueError, 'unexpected CAN frame'):
                self.emulate(replace)

    def test_unexpected_activity_interrupts_silence(self):
        with self.assertRaisesRegex(ValueError, 'unexpected CAN activity'):
            self.emulate(unsolicited=True)


if __name__ == '__main__':
    unittest.main()
