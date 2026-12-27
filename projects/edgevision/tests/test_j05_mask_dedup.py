"""Synthetic non-regression checks for the optional J05 mask cache ablation."""
import hashlib
import json
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'tools'))
import j05_mask_dedup as tool


def det(score, rect, cls=39, box=None):
    return {'box': box or rect, 'score': score, 'class_id': cls,
            'appearance': [0.8, 0.2], 'mask': {'size': [100, 160], 'rect': rect}}


def frame(*dets):
    return {'session': 'fixture', 'generation': 1, 'frame_id': 3,
            't_s': 0.1, 't_ns': 100000000, 'size': [160, 100],
            'hands': [{'source': 'wrist', 'box': [5, 2, 65, 63]}],
            'detections': list(dets)}


def rectangle(mask):
    x1, y1, x2, y2 = mask['rect']
    result = np.zeros(mask['size'], bool)
    result[y1:y2, x1:x2] = True
    return result


def pair():
    # Cropped and full hypotheses: box IoU 0.45, mask IoU 0.75.
    return det(.50, [20, 0, 60, 48], box=[20, 0, 60, 80]), det(.39, [20, 0, 60, 36])


class MaskDedup(unittest.TestCase):
    def setUp(self):
        decoder = patch.object(tool, 'decode', rectangle)
        decoder.start()
        self.addCleanup(decoder.stop)

    def test_nested_mask_preserves_higher_score_independent_of_order_or_area(self):
        full, crop = pair()
        self.assertEqual(tool.inspect_frame(frame(full, crop))['proposed_drop'], [1])
        self.assertEqual(tool.inspect_frame(frame(crop, full))['proposed_drop'], [0])
        self.assertEqual(tool.inspect_frame(frame(full, dict(crop, score=.60)))['proposed_drop'], [0])
        self.assertEqual(tool.inspect_frame(frame(full, dict(crop, score=.50)))['proposed_drop'], [])

    def test_only_same_class_and_substantial_pixel_overlap(self):
        full, crop = pair()
        for other in (dict(crop, class_id=41), det(.4, [80, 0, 120, 50]),
                      det(.4, [20, 50, 60, 80]), det(.4, [20, 0, 60, 10]),
                      det(.4, [20, 0, 20, 0], box=crop['box']),
                      det(.4, [20, 0, 60, 36], box=[15, 0, 65, 36])):
            with self.subTest(other=other):
                self.assertEqual(tool.inspect_frame(frame(full, other))['proposed_drop'], [])
        mixed = tool.inspect_frame(frame(full, dict(full, class_id=41)))
        self.assertEqual(mixed['overlapping_pairs'][0]['reason'], 'cross_class_keep')
        self.assertEqual(mixed['proposed_drop'], [])

    def test_competing_duplicates_are_not_suppressed(self):
        full, crop = pair()
        self.assertEqual(tool.inspect_frame(frame(full, crop, dict(full, score=.8)))['proposed_drop'], [])

    def test_stream_control_audit_and_filtered_copy(self):
        full, crop = pair()
        other = det(.8, [99, 3, 140, 80], cls=41)
        raw = frame(full, other, crop)
        untouched = dict(frame(), frame_id=4, t_s=.2)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            src = root / 'source.jsonl'
            data = (json.dumps(raw) + '\r\n' + json.dumps(untouched) + '\n').encode()
            src.write_bytes(data)
            control = tool.process(src, root / 'control')
            self.assertEqual((root / 'control/frames.jsonl').read_bytes(), data)
            self.assertEqual(control['changed_frames'], 0)
            out = root / 'trial'
            trial = tool.process(src, out, apply=True)
            self.assertEqual(trial['source_sha256'], hashlib.sha256(data).hexdigest())
            self.assertEqual(trial['changed_frames'], 1)
            self.assertEqual(trial['class_counts_after'], {39: 1, 41: 1})
            a, b = map(json.loads, (out / 'frames.jsonl').read_text().splitlines())
            self.assertEqual(a, frame(full, other))
            self.assertEqual(b, untouched)
            entry = json.loads((out / 'audit.jsonl').read_text().splitlines()[0])
            self.assertEqual(entry['dropped'], [2])
            self.assertEqual([d['class_id'] for d in entry['original']], [39, 41, 39])
            with self.assertRaises(FileExistsError):
                tool.process(src, out, apply=True)
            self.assertEqual(src.read_bytes(), data)

    def test_inconsistent_input_does_not_publish_a_replay_cache(self):
        full, crop = pair()
        full['mask']['size'] = [160, 100]
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            path = root / 'source.jsonl'
            path.write_text(json.dumps(frame()) + '\n' + json.dumps(frame(full, crop)) + '\n')
            with self.assertRaisesRegex(ValueError, 'size mismatch'):
                tool.process(path, root / 'trial', apply=True)
            self.assertFalse((root / 'trial/frames.jsonl').exists())


class CocoRoundTrip(unittest.TestCase):
    def test_compressed_coco_rle(self):
        try:
            from pycocotools import mask as coco
        except ImportError as exc:
            self.skipTest(str(exc))
        record = frame(*pair())
        for d in record['detections']:
            pixels = np.asfortranarray(rectangle(d['mask']), dtype=np.uint8)
            d['mask'] = coco.encode(pixels)
            d['mask']['counts'] = d['mask']['counts'].decode()
        inspected = tool.inspect_frame(json.loads(json.dumps(record)))
        self.assertEqual(inspected['proposed_drop'], [1])
        self.assertAlmostEqual(inspected['overlapping_pairs'][0]['mask_iou'], .75)


if __name__ == '__main__':
    unittest.main()
