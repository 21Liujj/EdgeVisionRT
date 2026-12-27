#!/usr/bin/env python3
"""Linux SocketCAN self-test on a private vcan0 only. Never configures a link."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import select
import socket
import struct
import subprocess
import sys
import time

import j06_can as hb

IFACE = 'vcan0'
CAN_FRAME = struct.Struct('=IB3x8s')  # Linux struct can_frame, native can_id
MS = 1_000_000
EXPECTED = ['CONFIRMING', 'READY', 'STALE', 'OFFLINE', 'CONFIRMING', 'READY']


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def isolated_namespace():
    """Require unshare -Urn semantics, even if /proc/1/ns/net is inaccessible."""
    require(sys.platform.startswith('linux'), 'Linux required')
    import fcntl
    uid_map = Path('/proc/self/uid_map').read_text().split()
    require(len(uid_map) == 3 and uid_map[0] == '0' and uid_map[2] == '1',
            'expected a private single-user mapping')
    with open('/proc/self/ns/net', 'rb') as net:
        owner = fcntl.ioctl(net.fileno(), 0xb701)  # linux/nsfs.h NS_GET_USERNS
        try:
            require(os.path.samestat(os.fstat(owner), os.stat('/proc/self/ns/user')),
                    'network namespace does not belong to this private user namespace')
        finally:
            os.close(owner)
        return os.fstat(net.fileno()).st_ino


def check_links(links):
    require(isinstance(links, list) and len(links) == 2 and
            {r['ifname'] for r in links} == {'lo', IFACE}, 'expected only lo and vcan0')
    link = next(r for r in links if r['ifname'] == IFACE)
    require(link.get('link_type') == 'can' and link.get('linkinfo', {}).get('info_kind') == 'vcan',
            'kernel did not identify vcan0 as vcan')
    require('UP' in link.get('flags', []), 'vcan0 is down')
    index = link.get('ifindex')
    require(type(index) is int and 0 < index < 2**31, 'invalid interface index')
    return index


def verified_link():
    namespace = isolated_namespace()
    ip = next((p for p in ('/usr/sbin/ip', '/sbin/ip', '/usr/bin/ip', '/bin/ip') if Path(p).is_file()), None)
    require(ip, 'iproute2 required')
    raw = subprocess.check_output([ip, '-j', '-d', 'link', 'show'], timeout=3)
    index = check_links(json.loads(raw))
    require(socket.if_nametoindex(IFACE) == index, 'link changed during check')
    return dict(netns=namespace, name=IFACE, kind='vcan', ifindex=index)


def bind_verified(sock, link):
    # Pin the verified nonzero index. A name-based bind would resolve the
    # interface again after the type check. Index zero would select every bus.
    require(verified_link() == link, 'link changed before bind')
    addr = struct.pack('=H2xi16x', socket.AF_CAN, link['ifindex'])
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.bind(sock.fileno(), addr, len(addr)) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    require(sock.getsockname() == (IFACE,), 'unexpected CAN binding')
    sock.settimeout(1)


def exchange(tx, rx, log):
    """Use measured host reception times. Never synthesize a successful read."""
    start = time.monotonic_ns()
    monitor = hb.Monitor()
    trace = []

    def record(**fields):
        event = dict(at_ms=(time.monotonic_ns() - start) // MS, **fields)
        print(json.dumps(event, sort_keys=True), file=log, flush=True)
        trace.append(monitor.step(event))

    def silence(ms):
        until = time.monotonic_ns() + ms * MS
        while True:
            remaining = until - time.monotonic_ns()
            if remaining <= 0:
                return
            if select.select([rx], [], [], remaining / 1e9)[0]:
                raise ValueError('unexpected CAN activity during silence')

    def beat(seq):
        tick = ((time.monotonic_ns() - start) // MS) & 0xffffffff
        data = hb.Heartbeat(seq, 7, hb.READY, 0, tick).encode()
        wire = CAN_FRAME.pack(hb.CAN_ID, 8, data)
        require(tx.send(wire) == CAN_FRAME.size, 'short CAN send')
        received, peer = rx.recvfrom(72)
        require(peer == (IFACE,) and received == wire, 'unexpected CAN frame or interface')
        can_id, dlc, payload = CAN_FRAME.unpack(received)
        record(can_id=can_id, dlc=dlc, data=payload.hex())

    beat(254)
    silence(100)
    beat(255)
    silence(hb.STALE_MS)
    record()
    silence(hb.OFFLINE_MS - hb.STALE_MS)
    record()
    silence(100)
    beat(0)
    silence(100)
    beat(1)
    require([row['state'] for row in trace] == EXPECTED, 'unexpected timing or readiness transitions')
    require(monitor.counts['accepted'] == 4 and monitor.counts['stale_entries'] == 1 and
            monitor.counts['offline_entries'] == 1, 'heartbeat accounting mismatch')
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['selftest'])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        args.out.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        parser.error(str(error))
    events = args.out / 'events.jsonl'
    report = dict(mode='linux_vcan', physical_can_tested=False, vision='NOT_OBSERVED',
                  start_ns=time.monotonic_ns(), status='BLOCKED', argv=sys.argv,
                  source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in (Path(__file__), Path(hb.__file__))})
    try:
        link = report['interface'] = verified_link()
        with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as rx, \
                socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as tx:
            bind_verified(rx, link)
            bind_verified(tx, link)
            require(verified_link() == link, 'link changed after bind')
            report['status'] = 'FAIL'
            with events.open('x', encoding='utf-8', newline='\n') as log:
                trace = exchange(tx, rx, log)
            replay = hb.replay(json.loads(line) for line in events.read_text(encoding='utf-8').splitlines())
            require(trace == replay['trace'], 'live/replay disagreement')
            report.update(replay, status='VCAN_PASS', tx_frames=4, rx_frames=4,
                          reconfirm_ms=trace[-1]['at_ms'] - trace[-2]['at_ms'])
    except (OSError, AttributeError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as error:
        report['error'] = f'{type(error).__name__}: {error}'
    if events.exists():
        report['input_sha256'] = hashlib.sha256(events.read_bytes()).hexdigest()
    report.update(end_ns=time.monotonic_ns(), exit_code=int(report['status'] != 'VCAN_PASS'))
    with (args.out / 'report.json').open('x', encoding='utf-8') as output:
        print(json.dumps(report, indent=2), file=output)
    print(json.dumps({k: v for k, v in report.items() if k != 'trace'}))
    return report['exit_code']


if __name__ == '__main__':
    sys.exit(main())
