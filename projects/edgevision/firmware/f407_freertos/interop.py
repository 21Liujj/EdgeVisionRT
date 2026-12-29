"""Cross-check the C service with the project's independent wire v1 codec."""
import json
from pathlib import Path
import struct
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from j06_protocol import ACK, HELLO, SET_SESSION, TIME_REQUEST, TIME_RESPONSE, Frame


def run(exe, packets):
    source = ''.join(f'{us} {data.hex()}\n' for us, data in packets)
    result = subprocess.run([exe], input=source, text=True, check=True, capture_output=True)
    rows = result.stdout.splitlines()
    stats = json.loads(rows.pop())
    if len(rows) != len(packets):
        raise ValueError('unexpected output length')
    return [None if row == '-' else Frame.decode(bytes.fromhex(row)) for row in rows], stats


def request(seq, sid=7):
    return Frame(TIME_REQUEST, seq, sid, 99, struct.pack('<I', seq)).encode()


def light_test(exe, mode):
    def light(seq, payload, sid=7):
        return Frame(0x40, seq, sid, 0, payload).encode()

    start = Frame(SET_SESSION, 0, 7, 12).encode()
    off, on = bytes([0]), bytes([1])
    corrupt = bytearray(light(1, off))
    corrupt[-1] ^= 1
    cases = [(0, light(1, off)), (1, start + light(1, off)), (2, light(1, off, sid=9)),
             (3, light(1, bytes([2]))), (4, light(1, off + on)), (5, corrupt),
             (6, Frame(0x20, 1, 7, 0, bytes(3)).encode()), (7, light(1, off)),
             (8, light(1, on)), (9, light(2, on)), (3000010, light(3, off))]
    responses, stats = run(exe, cases)
    expected = {} if mode == 'disabled' else {7: 1, 9: 2}
    for i in range(2, 10):
        answer = None
        if i in expected:
            seq = expected[i]
            answer = Frame(ACK, seq, 7, i, struct.pack('<BBI', 0x40, 0, seq))
        if responses[i] != answer:
            raise ValueError(f'backlight response {i} differs')
    if (stats['light_changes'] != len(expected) or stats['levels'] !=
            {'active-low':2, 'active-high':1, 'disabled':0}[mode] or responses[-1].kind != HELLO):
        raise ValueError('backlight isolation, level, or expiry failed')
    return dict(inputs=len(cases), accepted=len(expected), simulated_pin_changes=stats['light_changes'])


def test(exe, mode):
    hello = Frame(HELLO, 0, 0, 0, struct.pack('<HHI', 0, 1, 0))
    start = Frame(SET_SESSION, 0, 7, 12).encode()
    ack = Frame(ACK, 0, 7, 20, struct.pack('<BBI', SET_SESSION, 0, 0))
    corrupt = start[:-1] + bytes([start[-1] ^ 1])
    unsupported = Frame(0x60, 1, 7, 0, start + bytes(256-len(start))).encode()
    packets = [(0, b''), (10, b'\x00\xa5' + start[:9]), (20, start[9:]),
               (30, start), (40, request(1, 42)), (50, request(0xffffffff)),
               (60, request(0)), (70, request(0)), (80, request(0x80000000)),
               (90, Frame(SET_SESSION, 0, 8, 0).encode()),
               (100, b''.join(request(i) for i in range(1, 6))),
               (110, b''), (120, b''), (130, b''), (140, b''),
               (150, corrupt + unsupported), (200, start[:10]), (200200, start[10:]),
               (3000100, request(6)), (3000200, start)]
    frames, stats = run(exe, packets)
    expected = {0: hello, 2: ack, 3: ack,
                18: Frame(HELLO, 0, 0, 3000100, hello.payload),
                19: Frame(ACK, 0, 7, 3000200, ack.payload)}
    for seq, (index, rid, received) in enumerate(
            [(5, 0xffffffff, 50), (6, 0, 60)] + [(10+i, 1+i, 100) for i in range(4)], 1):
        sent = packets[index][0]
        expected[index] = Frame(TIME_RESPONSE, seq, 7, sent, struct.pack('<IQQ', rid, received, sent))
    for i, actual in enumerate(frames):
        if actual != expected.get(i):
            raise ValueError(f'packet {i}: {actual!r} != {expected.get(i)!r}')
    for key, value in dict(crc=1, unsupported=1, stale=3, duplicate=3, lease_expired=1,
                           tx_full=1, sessions=2, partial=1).items():
        if stats[key] != value:
            raise ValueError(f'{key}: {stats[key]} != {value}')

    # Each one-bit flip must be rejected, with bounded recovery on the next packet.
    flipped = []
    for msg in (start, request(1)):
        for i in range(len(msg)*8):
            bad = bytearray(msg)
            bad[i//8] ^= 1 << (i%8)
            flipped.append(bad)
    batch = [(0, start)] + [(i+1, data) for i, data in enumerate(flipped)] + [(250000, request(2))]
    responses, _ = run(exe, batch)
    if (any(responses[1:-1]) or not responses[-1] or responses[-1].kind != TIME_RESPONSE
            or responses[-1].payload[:4] != struct.pack('<I', 2)):
        raise ValueError('one-bit fault was accepted or recovery failed')
    # Fragment the same request at every internal byte boundary.
    fragments = [(0, start)]
    for i in range(1, len(request(1))):
        packet = request(i)
        fragments.extend([(2*i, packet[:i]), (2*i+1, packet[i:])])
    results, _ = run(exe, fragments)
    for i in range(1, len(request(1))):
        t = 2*i+1
        if results[2*i-1] or results[2*i] != Frame(TIME_RESPONSE, i, 7, t, struct.pack('<IQQ', i,t,t)):
            raise ValueError(f'fragment {i}')
    return dict(ring_offsets=1024, ndtr_only_missed_full_laps=1024, rejected_full_laps=1024,
                backlight=light_test(exe, mode), faulted_commands_rejected=len(flipped), split_positions=27,
                ordered_packets=len(packets), expected_replies=len(expected), counters=stats)


if __name__ == '__main__':
    print(json.dumps(test(sys.argv[1], sys.argv[2])))
