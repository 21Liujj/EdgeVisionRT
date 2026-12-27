"""Host-only DP v1 codec, ordering and pixel projection checks."""
import binascii
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import j06_display as dp


def corruptions():
    good = dp.demo()[0].encode()
    for bit in range(8 * len(good)):
        raw = bytearray(good)
        raw[bit//8] ^= 1 << (bit % 8)
        yield bytes(raw)
    # Malformed content with valid checksums must still fail.
    for offset, value in [(0, 0), (2, 2), (3, 2), (3, 0), (13, 0), (21, 255), (25, 4)]:
        raw = bytearray(good[:-2])
        raw[offset] = value
        yield bytes(raw) + binascii.crc_hqx(raw, 0xffff).to_bytes(2, 'little')


# Compile a tiny stdin/stdout shim in the test temp directory, never for the MCU.
HARNESS = r'''
#include "display_packet.h"
#include <stdio.h>
int main(void) {
    display_cursor_t cursor = {0};
    uint8_t in[30], out[30];
    unsigned w, h, byte;
    while (scanf("%u%u", &w, &h) == 2) {
        for (unsigned i = 0; i < 30; ++i) {
            if (scanf("%2x", &byte) != 1) return 2;
            in[i] = (uint8_t)byte;
        }
        display_packet_t p;
        if (display_packet_decode(in, 29, &p) || display_packet_decode(in, 31, &p)) return 3;
        if (!display_packet_decode(in, sizeof in, &p)) { puts("invalid"); continue; }
        if (display_packet_encode(&p, out, 29) || display_packet_encode(&p, out, sizeof out) != 30) return 4;
        display_box_t b;
        bool visible = display_packet_project(&p, (uint16_t)w, (uint16_t)h, &b);
        printf("%d %d %u %u %u %u %lu %lu %u %u ", display_packet_accept(&cursor, &p), visible,
               (unsigned)b.x, (unsigned)b.y, (unsigned)b.w, (unsigned)b.h,
               (unsigned long)p.generation, (unsigned long)p.seq,
               (unsigned)p.confidence_milli, (unsigned)p.class_id);
        for (unsigned i = 0; i < 30; ++i) printf("%02x", (unsigned)out[i]);
        putchar('\n');
    }
    return 0;
}
'''


class DisplayTest(unittest.TestCase):
    def test_fixed_wire_and_clear(self):
        box, clear = dp.demo()
        self.assertEqual(box.encode().hex(), '44500101010000006400000080026801a0005a004001b4009d0327004bc7')
        self.assertEqual(clear.encode().hex(), '44500100010000006500000080026801000000000000000000000000848b')
        for p in (box, clear):
            self.assertEqual(dp.DisplayPacket.decode(p.encode()), p)
        self.assertEqual(box.project(320, 240), (80, 75, 160, 90))
        self.assertEqual(box.project(240, 320), (60, 125, 120, 69))
        self.assertIsNone(clear.project(320, 240))
        self.assertEqual(box.project(1, 1), (0, 0, 1, 1))

    def test_bounds_crc_and_truncation(self):
        p = dp.demo()[0]
        for raw in [*corruptions(), p.encode()[:-1], p.encode() * 2]:
            with self.assertRaises(ValueError):
                dp.DisplayPacket.decode(raw)
        for bad in [dict(valid=1), dict(seq=True), dict(seq=-1), dict(generation=1 << 32),
                    dict(width=0), dict(x=639), dict(h=0), dict(class_id=65536), dict(confidence_milli=1001)]:
            with self.assertRaises(ValueError):
                replace(p, **bad)
        with self.assertRaises(ValueError):
            p.project(0, 200)

    def test_duplicate_old_and_half_range_frames_do_not_move_cursor(self):
        cursor = dp.DisplayCursor()
        stream = [(0xffffffff, 0xffffffff), (0xffffffff, 0), (0xffffffff, 0), (0xffffffff, 0x80000000),
                  (0, 0), (0xffffffff, 2), (0x80000000, 1), (0, 1), (0, 0)]
        self.assertEqual([cursor.accept(dp.DisplayPacket(g, n, 1, 1)) for g, n in stream],
                         [True, True, False, False, True, False, False, True, False])

    def test_cli(self):
        base = [sys.executable, '-B', dp.__file__, '--width', '320', '--height', '240']
        demo = json.loads(subprocess.check_output(base + ['--demo']))
        result = json.loads(subprocess.check_output(base + ['--decode', demo['packets'][0]['wire_hex']]))
        self.assertEqual(result['packets'][0], demo['packets'][0])
        self.assertFalse(result['physical_display_tested'])

    @unittest.skipUnless(shutil.which('gcc'), 'GCC required for C cross-check')
    def test_c99_roundtrip_and_projection(self):
        box, clear = dp.demo()
        cases = [(p, 320, 240) for p in (box, box, clear, box)]
        cases += [(replace(box, generation=2, seq=0), 240, 320),
                  (dp.DisplayPacket(2, 1, 65535, 65535, 65534, 65534, 1, 1, 1000, 65535, True), 65535, 65535),
                  (dp.DisplayPacket(2, 2, 1, 65535, 0, 65534, 1, 1, 0, 0, True), 1, 1),
                  (replace(box, generation=3, seq=0xffffffff), 801, 481),
                  (replace(box, generation=3, seq=0), 480, 800)]
        rows, expected = [], []
        cursor = dp.DisplayCursor()
        for p, w, h in cases:
            data = p.encode().hex()
            rows.append(f'{w} {h} {data}')
            fields = [int(cursor.accept(p)), int(p.valid), *(p.project(w, h) or (0, 0, 0, 0)),
                      p.generation, p.seq, p.confidence_milli, p.class_id, data]
            expected.append(' '.join(map(str, fields)))
        for raw in corruptions():
            rows.append('320 240 ' + raw.hex())
            expected.append('invalid')
        src = ROOT / 'firmware' / 'workcell'
        with tempfile.TemporaryDirectory() as tmp:
            binary = str(Path(tmp) / 'check.exe')
            subprocess.run(['gcc', '-std=c99', '-Wall', '-Wextra', '-Werror', '-I', str(src),
                            str(src / 'display_packet.c'), '-x', 'c', '-', '-o', binary],
                           input=HARNESS, text=True, check=True)
            result = subprocess.run([binary], input='\n'.join(rows)+'\n', capture_output=True, text=True, check=True)
            self.assertEqual(result.stdout.splitlines(), expected)


if __name__ == '__main__':
    unittest.main()
