"""Offline DP v1 proposal. No serial I/O, pixel data or existing firmware changes.

Match the web frame by (generation, seq). Use original source pixels, not model
input coordinates. A clear packet advances the frame number and removes the box.
115200 8N1: 30 bytes, 300 line bits, about 2.604 ms before any queueing.
"""
import argparse
import binascii
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import struct


BODY = struct.Struct('<2sBBII8H')
SIZE = BODY.size + 2


def check_uint(value, maximum, minimum=0):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError('integer out of range')


@dataclass(frozen=True)
class DisplayPacket:
    generation: int
    seq: int
    width: int
    height: int
    x: int = 0
    y: int = 0
    w: int = 0
    h: int = 0
    confidence_milli: int = 0
    class_id: int = 0
    valid: bool = False

    def __post_init__(self):
        check_uint(self.generation, 0xffffffff)
        check_uint(self.seq, 0xffffffff)
        check_uint(self.width, 65535, 1)
        check_uint(self.height, 65535, 1)
        check_uint(self.confidence_milli, 1000)
        for value in (self.x, self.y, self.w, self.h, self.class_id):
            check_uint(value, 65535)
        if type(self.valid) is not bool:
            raise ValueError('valid must be bool')
        if self.valid:
            if not self.w or not self.h or self.x + self.w > self.width or self.y + self.h > self.height:
                raise ValueError('box outside source')
        elif any((self.x, self.y, self.w, self.h, self.confidence_milli, self.class_id)):
            raise ValueError('clear packet must contain zero box fields')

    def encode(self):
        data = BODY.pack(b'DP', 1, int(self.valid), self.generation, self.seq, self.width, self.height,
                         self.x, self.y, self.w, self.h, self.confidence_milli, self.class_id)
        return data + struct.pack('<H', binascii.crc_hqx(data, 0xffff))

    @classmethod
    def decode(cls, data):
        if len(data) != SIZE:
            raise ValueError('length')
        if binascii.crc_hqx(data[:-2], 0xffff) != int.from_bytes(data[-2:], 'little'):
            raise ValueError('crc')
        magic, version, flags, *fields = BODY.unpack(data[:-2])
        if (magic, version) != (b'DP', 1) or flags not in (0, 1):
            raise ValueError('header')
        return cls(*fields, valid=bool(flags))

    def project(self, lcd_width, lcd_height):
        """Return LCD xywh, fitting the whole source centered with black bars."""
        check_uint(lcd_width, 65535, 1)
        check_uint(lcd_height, 65535, 1)
        if not self.valid:
            return None
        w = min(lcd_width, max(1, lcd_height * self.width // self.height))
        h = min(lcd_height, max(1, lcd_width * self.height // self.width))
        x0, y0 = self.x * w // self.width, self.y * h // self.height
        x1 = ((self.x + self.w) * w + self.width - 1) // self.width
        y1 = ((self.y + self.h) * h + self.height - 1) // self.height
        return ((lcd_width - w)//2 + x0, (lcd_height - h)//2 + y0, x1 - x0, y1 - y0)


class DisplayCursor:
    """One cursor per stream. No wall-time freshness claim."""
    def __init__(self):
        self.last = None

    def accept(self, packet):
        if self.last is not None:
            step = packet.generation - self.last.generation
            if step == 0:
                step = packet.seq - self.last.seq
            if not 0 < (step & 0xffffffff) < 0x80000000:
                return False
        self.last = packet
        return True


def demo():
    return [DisplayPacket(1, 100, 640, 360, 160, 90, 320, 180, 925, 39, True),
            DisplayPacket(1, 101, 640, 360)]


def report(packets, width, height):
    rows = []
    for p in packets:
        raw = p.encode()
        decoded = DisplayPacket.decode(raw)
        rows.append(dict(**asdict(decoded), wire_hex=raw.hex(), lcd_xywh=decoded.project(width, height)))
    return dict(protocol='DP-v1', packet_bytes=SIZE, baud=115200, format='8N1',
                lcd_size=[width, height], physical_display_tested=False, packets=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--demo', action='store_true')
    mode.add_argument('--decode', metavar='HEX')
    parser.add_argument('--width', type=int, required=True)
    parser.add_argument('--height', type=int, required=True)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    try:
        items = demo() if args.demo else [DisplayPacket.decode(bytes.fromhex(args.decode))]
        text = json.dumps(report(items, args.width, args.height), indent=2)
        if args.out:
            with args.out.open('x', encoding='utf-8') as stream:
                stream.write(text + '\n')
        print(text)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
