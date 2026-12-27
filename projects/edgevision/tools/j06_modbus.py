#!/usr/bin/env python3
"""Read-only Modbus RTU bench fixture on private Linux PTYs. No device argument."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import select
import struct
import sys
from threading import Event
import time


def crc16(data):
    crc = 0xffff
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0xa001 if crc & 1 else 0)
    return crc


def frame(body):
    return body + struct.pack('<H', crc16(body))


# This is the entire client request vocabulary. Register words are big-endian.
REQUEST = frame(bytes.fromhex('010400000003'))
TIMEOUT_MS = 150


def validate(response, previous=None, timed_out=False):
    """previous is the last accepted counter, never a value from an invalid read."""
    result = dict(valid=False, presence=None, sample_counter=None, fault_code=None,
                  exception_code=None, reason=None)
    if timed_out:
        reason = 'TIMEOUT'
    elif len(response) not in (5, 11):
        reason = 'BAD_LENGTH'
    elif crc16(response) != 0:
        reason = 'BAD_CRC'
    elif response[0] != 1:
        reason = 'WRONG_UNIT'
    elif response[1] not in (4, 0x84):
        reason = 'WRONG_FUNCTION'
    elif response[1] == 0x84 and len(response) == 5:
        result['exception_code'] = response[2]
        reason = 'EXCEPTION'
    elif response[1] != 4 or len(response) != 11 or response[2] != 6:
        reason = 'BAD_LENGTH'
    else:
        presence, counter, fault = struct.unpack('>HHH', response[3:9])
        if presence not in (0, 1):
            reason = 'BAD_PRESENCE'
        else:
            result.update(sample_counter=counter, fault_code=fault)
            if fault:
                reason = 'SENSOR_FAULT'
            elif counter == previous:
                reason = 'DUPLICATE_COUNTER'
            elif previous is not None and (counter - previous) % 65536 >= 32768:
                reason = 'OLD_COUNTER'
            else:
                result.update(valid=True, presence=presence)
                reason = 'OK'
    result['reason'] = reason
    return result


def scenarios():
    def reply(counter, presence=1, fault=0, unit=1, func=4, count=6):
        return frame(struct.pack('>BBBHHH', unit, func, count, presence, counter, fault))

    good = reply(65535)
    return [
        ('split', reply(65534), 'OK'),
        ('crc', good[:-1] + bytes([good[-1] ^ 1]), 'BAD_CRC'),
        ('unit', reply(65535, unit=2), 'WRONG_UNIT'),
        ('function', reply(65535, func=3), 'WRONG_FUNCTION'),
        ('length', reply(65535, count=4), 'BAD_LENGTH'),
        ('exception', frame(b'\x01\x84\x02'), 'EXCEPTION'),
        ('range', reply(65535, presence=2), 'BAD_PRESENCE'),
        ('before_wrap', reply(65535, presence=0), 'OK'),
        ('wrap', reply(0), 'OK'),
        ('duplicate', reply(0), 'DUPLICATE_COUNTER'),
        ('old', reply(65535), 'OLD_COUNTER'),
        ('fault', reply(1, fault=9), 'SENSOR_FAULT'),
        ('late', reply(2, presence=0), 'TIMEOUT'),
        ('recovery', reply(3), 'OK'),
    ]


@contextmanager
def terminal():
    import tty
    master, slave = os.openpty()
    try:
        tty.setraw(slave)
        yield master, slave
    finally:
        os.close(master)
        os.close(slave)


def send(fd, data):
    while data:
        n = os.write(fd, data)
        if n <= 0:
            raise ConnectionError('PTY write failed')
        data = data[n:]


def receive(fd, deadline_ns, size=None):
    """Bound each read and use one absolute deadline across all fragments."""
    buf, chunks = bytearray(), []
    while True:
        remaining = deadline_ns - time.monotonic_ns()
        if remaining <= 0 or not select.select([fd], [], [], remaining / 1e9)[0]:
            return bytes(buf), chunks, True
        piece = os.read(fd, 4)
        if not piece:
            raise ConnectionError('PTY closed during read')
        buf.extend(piece)
        chunks.append(piece.hex())
        if time.monotonic_ns() > deadline_ns:
            return bytes(buf), chunks, True
        expected = size or (5 if buf[1:2] == b'\x84' else 11)
        if len(buf) >= expected:
            # Reject trailing bytes already queued, including two concatenated replies.
            if len(buf) >= 256 or not select.select([fd], [], [], 0)[0]:
                return bytes(buf), chunks, False


def sensor(master, case, reply, release):
    request, _, expired = receive(master, time.monotonic_ns() + 2_000_000_000, len(REQUEST))
    if expired or request != REQUEST:
        raise ValueError('only station 1 FC04 offset 0 quantity 3 is permitted')
    if case == 'late':
        # Force the response strictly after the client's timeout verdict.
        if not release.wait(2):
            raise TimeoutError('late-reply barrier')
    if case == 'split':
        send(master, reply[:2])
        time.sleep(.002)
        send(master, reply[2:6])
        time.sleep(.002)
        send(master, reply[6:])
    else:
        send(master, reply)
    return request


def transact(pool, endpoints, case, reply, previous):
    master, slave = endpoints
    release = Event()
    future = pool.submit(sensor, master, case, reply, release)
    start = time.monotonic_ns()
    try:
        send(slave, REQUEST)
        data, chunks, expired = receive(slave, start + TIMEOUT_MS * 1_000_000)
        end = time.monotonic_ns()
    finally:
        release.set()
    request = future.result(timeout=3)
    late = b''
    if expired and case == 'late':
        # Only the old endpoint may consume this response. It never reaches validate().
        late, _, still_missing = receive(slave, time.monotonic_ns() + 500_000_000)
        if still_missing or late != reply:
            raise ValueError('late response was not isolated')
    return dict(case=case, request_hex=request.hex(), response_hex=data.hex(), rx_chunks=chunks,
                start_ns=start, end_ns=end, late_hex=late.hex(),
                **validate(data, previous, expired))


def exercise(log):
    pending = iter(enumerate(scenarios(), 1))
    epoch, previous, counts = 0, None, Counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        while True:
            epoch += 1
            with terminal() as endpoints:
                for tx, (case, reply, expected) in pending:
                    row = transact(pool, endpoints, case, reply, previous)
                    row.update(tx_id=tx, pty_epoch=epoch)
                    log.write(json.dumps(row, sort_keys=True) + '\n')
                    log.flush()
                    counts[row['reason']] += 1
                    if row['reason'] != expected:
                        raise ValueError(f'{case}: expected {expected}, got {row["reason"]}')
                    if row['valid']:
                        previous = row['sample_counter']
                    if row['reason'] == 'TIMEOUT':
                        # RTU has no transaction ID. Retire both PTY ends before retrying.
                        break
                else:
                    return dict(transactions=sum(counts.values()), counts=dict(counts),
                                valid=counts['OK'], invalid=sum(counts.values()) - counts['OK'],
                                pty_epochs=epoch, last_valid_counter=previous)


def selftest(out):
    if not sys.platform.startswith('linux'):
        raise RuntimeError('Linux PTYs required. No physical device is supported.')
    out.mkdir(parents=True, exist_ok=False)
    report = dict(mode='PTY_SIMULATION', physical_rs485_tested=False, protocol='Modbus RTU',
                  unit=1, function=4, offset=0, quantity=3, timeout_ms=TIMEOUT_MS,
                  clock='host monotonic_ns, PTY only', start_ns=time.monotonic_ns(),
                  request_hex=REQUEST.hex(), status='FAIL')
    path = out / 'events.jsonl'
    try:
        with path.open('x', encoding='utf-8', newline='\n') as log:
            report.update(exercise(log))
        if (report['transactions'], report['valid'], report['pty_epochs'], report['last_valid_counter']) != (14, 4, 2, 3):
            raise ValueError('transaction accounting mismatch')
        report['status'] = 'PASS'
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    report.update(end_ns=time.monotonic_ns(), events_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('selftest').add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        result = selftest(args.out)
    except (RuntimeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result))
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
