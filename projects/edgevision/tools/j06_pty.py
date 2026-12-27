"""Linux-only simulated MCU for the existing mcu_bridge_probe executable.

Both endpoints are fresh pseudo-terminals. No serial path is accepted.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import select
import struct
import subprocess
import sys
import tempfile
import time

from j06_protocol import (ACK, HELLO, IMU, SENSOR_INFO, SET_SESSION, TIME_REQUEST,
                          TIME_RESPONSE, Frame, HEADER, LENGTH)


@contextmanager
def terminal():
    import tty
    master, slave = os.openpty()
    try:
        tty.setraw(slave)
        os.set_blocking(master, False)
        yield master, os.ttyname(slave)
    finally:
        os.close(master)
        os.close(slave)


def send(fd, data):
    end = time.monotonic() + 2
    while data:
        if not select.select([], [fd], [], max(0, end - time.monotonic()))[1]:
            raise TimeoutError('PTY write')
        size = os.write(fd, data)
        if not size:
            raise ConnectionError('PTY closed during write')
        data = data[size:]


def receive(fd, kind):
    end = time.monotonic() + 2
    data = bytearray()
    size = HEADER.size + LENGTH[kind] + 2
    while len(data) < size:
        if not select.select([fd], [], [], max(0, end - time.monotonic()))[0]:
            raise TimeoutError(f'waiting for PTY frame {kind:#x}')
        chunk = os.read(fd, min(5, size - len(data)))
        if not chunk:
            raise ConnectionError('PTY closed during read')
        data.extend(chunk)
    frame = Frame.decode(data)
    if frame.kind != kind:
        raise ValueError(f'expected {kind:#x}, got {frame.kind:#x}')
    return frame


def wait_event(log, name):
    # The native probe flushes each JSONL record. Wait for the event itself,
    # especially after open, which flushes the tty's input queue.
    end = time.monotonic() + 3
    pending = b''
    while time.monotonic() < end:
        pending += log.readline()
        if not pending.endswith(b'\n'):
            time.sleep(.002)
            continue
        event = json.loads(pending)
        pending = b''
        if event['event'] == name:
            return event
        if event['event'] == 'summary':
            break
    raise TimeoutError(f'probe did not report {name}')


def handshake(fd, log, old_sid=0):
    hello = Frame(HELLO, 0, 0, 1000, struct.pack('<HHI', 1, 11, 7)).encode()
    if not old_sid:
        bad_crc = hello[:-1] + bytes([hello[-1] ^ 1])
        bad_version = hello[:2] + b'\x02' + hello[3:]
        bad_length = hello[:4] + b'\xff\xff' + hello[6:]
        send(fd, b'noise' + bad_crc + bad_version + bad_length + hello[:7])
        wait_event(log, 'rx_bytes')
        send(fd, hello[7:])
    else:
        send(fd, hello)
    request = receive(fd, SET_SESSION)
    sid = request.sid
    if not sid or request.seq or sid == old_sid:
        raise ValueError('invalid SET_SESSION or stale session ID')

    def ack(session, seq):
        return Frame(ACK, 0, session, 2000, struct.pack('<BBI', SET_SESSION, 0, seq)).encode()

    good = ack(sid, 0)
    if not old_sid:
        # Leave an incomplete ACK past the 200 ms parser timeout. Only a
        # byte-identical SET_SESSION retry may follow the invalid ACKs.
        send(fd, ack(sid % 0xffffffff + 1, 0) + ack(sid, 1) + good[:9])
        if receive(fd, SET_SESSION) != request:
            raise ValueError('changed SET_SESSION retry')
    else:
        send(fd, ack(old_sid, 0))
    info = Frame(SENSOR_INFO, 1, sid, 3000, struct.pack('<HHBBBB', 1, 100, 0, 0, 2, 0)).encode()
    send(fd, good + good + info)
    if wait_event(log, 'handshake_ok')['session_id'] != sid:
        raise ValueError('wrong session accepted')
    return sid


def time_samples(fd, log, sid, count):
    for i in range(count):
        request = receive(fd, TIME_REQUEST)
        if request.sid != sid:
            raise ValueError('TIME_REQUEST from previous session')
        rid, = struct.unpack('<I', request.payload)
        stamp = time.monotonic_ns() // 1000
        reply = Frame(TIME_RESPONSE, 2 + i * 2, sid, stamp, struct.pack('<IQQ', rid, stamp, stamp))
        sample = Frame(IMU, 3 + i * 2, sid, stamp + 1, struct.pack('<I6hH', i, 0, 0, 16384, 0, 0, 0, 1))
        send(fd, reply.encode() + sample.encode())
        pair = wait_event(log, 'time_pair')
        if not pair['accepted'] or pair['request_id'] != rid:
            raise ValueError(f'simulated TIME pair rejected: {pair}')
        sample = wait_event(log, 'imu_sample')
        if i >= 2 and sample['estimated_host_sample_ns'] is None:
            raise ValueError('no clock estimate after three accepted pairs')


def simulate(probe, out):
    if not sys.platform.startswith('linux'):
        raise RuntimeError('Linux PTY required')
    trace = out / 'probe.jsonl'
    with tempfile.TemporaryDirectory(prefix='j06-') as work, terminal() as (new_fd, new_name), \
            trace.open('xb') as stdout, trace.open('rb') as log, (out / 'probe.stderr').open('xb') as stderr:
        link = Path(work) / 'tty'
        args = [str(probe.resolve(strict=True)), '--device', str(link), '--duration-ms', '15000',
                '--chunk', '5', '--imu', '1', '--clock', '1', '--known-bias', '1']
        process = None
        try:
            with terminal() as (fd, name):
                link.symlink_to(name)
                process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)
                wait_event(log, 'opened')
                first = handshake(fd, log)
                time_samples(fd, log, first, 1)
                second = handshake(fd, log, first)
                time_samples(fd, log, second, 1)
                # Swap the private symlink before dropping the old master.
                replacement = Path(work) / 'next'
                replacement.symlink_to(new_name)
                replacement.replace(link)
            lost = wait_event(log, 'disconnected')
            reopened = wait_event(log, 'opened')
            third = handshake(new_fd, log, second)
            time_samples(new_fd, log, third, 3)
            process.terminate()  # Native SIGTERM handler requests an orderly stop.
            summary = wait_event(log, 'summary')
            rc = process.wait(timeout=3)
            if rc or summary['handshakes'] != 3 or summary['time_pairs_accepted'] != 5:
                raise RuntimeError(f'probe exited {rc}: {summary}')
            return dict(probe_exit_code=rc, argv=args, sessions=[first, second, third],
                        disconnect_to_open_ms=reopened['ms'] - lost['ms'],
                        injected=['noise', 'crc', 'version', 'length', 'fragment', 'wrong_ack',
                                  'stale_ack', 'truncated_ack', 'retry', 'duplicate_ack',
                                  'hello_while_running', 'pty_disconnect_reopen'])
        finally:
            if process is not None and process.poll() is None:
                process.kill()
                process.wait(timeout=3)
