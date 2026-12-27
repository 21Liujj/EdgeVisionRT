"""Offline reference for the existing edge_protocol.h wire v1.

See edge_protocol.c (length table and finish_frame) and edge_parser.c.
No new packet types, boot ID or serial driver. Multi-byte fields are LE.
"""
import binascii
from collections import Counter
from dataclasses import dataclass
import struct

MAGIC = b'\xa5\x5a'
HEADER = struct.Struct('<2sBBHIIQ')
CRC = struct.Struct('<H')
HELLO, SET_SESSION, HEARTBEAT, ACK = 1, 2, 3, 4
IMU, SENSOR_INFO, SET_ALERT, TIME_REQUEST, TIME_RESPONSE, STATS = 16, 17, 32, 33, 34, 48
LENGTH = {HELLO: 8, SET_SESSION: 0, HEARTBEAT: 8, ACK: 6, IMU: 18, SENSOR_INFO: 8,
          SET_ALERT: 3, TIME_REQUEST: 4, TIME_RESPONSE: 20, STATS: 24}
MAX_PAYLOAD = 256


def check_header(data):
    magic, version, kind, length, seq, sid, stamp = HEADER.unpack_from(data)
    if magic != MAGIC:
        raise ValueError('magic')
    if version != 1:
        raise ValueError('version')
    if length > MAX_PAYLOAD:
        raise ValueError('length')
    if kind in LENGTH and LENGTH[kind] != length:
        raise ValueError('type_length')
    return kind, length, seq, sid, stamp


@dataclass(frozen=True)
class Frame:
    kind: int
    seq: int
    sid: int
    timestamp_us: int
    payload: bytes = b''

    def encode(self):
        data = HEADER.pack(MAGIC, 1, self.kind, len(self.payload), self.seq, self.sid, self.timestamp_us)
        check_header(data)
        data += self.payload
        return data + CRC.pack(binascii.crc_hqx(data[2:], 0xffff))

    @classmethod
    def decode(cls, data):
        if len(data) < HEADER.size + CRC.size:
            raise ValueError('truncated')
        kind, length, seq, sid, stamp = check_header(data)
        if len(data) != HEADER.size + length + CRC.size:
            raise ValueError('size')
        if binascii.crc_hqx(data[2:-2], 0xffff) != CRC.unpack(data[-2:])[0]:
            raise ValueError('crc')
        return cls(kind, seq, sid, stamp, bytes(data[HEADER.size:-2]))


class Parser:
    """Reassemble raw read chunks, keeping at most one 280-byte frame."""
    def __init__(self):
        self.buf = bytearray()
        self.start_ms = None
        self.errors = Counter()

    def reset(self):
        self.start_ms = None
        self.buf.clear()

    def feed(self, data, ms):
        if self.start_ms is not None and ms - self.start_ms >= 200:
            self.errors['partial_timeout'] += 1
            self.reset()
        frames = []
        for byte in data:
            self.buf.append(byte)
            while len(self.buf) >= 2:
                if self.buf[:2] != MAGIC:
                    del self.buf[0]
                    self.errors['discarded_bytes'] += 1
                    continue
                if self.start_ms is None:
                    self.start_ms = ms
                if len(self.buf) < HEADER.size:
                    break
                try:
                    length = check_header(self.buf)[1]
                    size = HEADER.size + length + CRC.size
                    if len(self.buf) < size:
                        break
                    frames.append(Frame.decode(self.buf[:size]))
                    del self.buf[:size]
                except ValueError as error:
                    self.errors[str(error)] += 1
                    del self.buf[0]  # retain an embedded frame or partial sync
                self.start_ms = None
        return frames
