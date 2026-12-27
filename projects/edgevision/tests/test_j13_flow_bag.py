"""Host-only J13 timeline and readback tests. No ROS installation, CDR codec or MCAP plugin."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import j13_flow_bag as flow


A, B = 'a' * 64, 'b' * 64


def frame(session, index, ns):
    return dict(session=session, generation=1, frame_id=index, t_ns=ns,
                size=[320, 180], hands=[], tracks=[])


def task(last, sid, prediction, sha):
    return dict(session=last['session'], sample_id=sid, last_frame=last['frame_id'],
                last_frame_t_ns=last['t_ns'], prediction=prediction, tracks_used=0,
                image_sha256='c' * 64, tracks_sha256=sha)


def write(path, rows):
    path.write_bytes(''.join(json.dumps(r) + '\n' for r in rows).encode())


class MemoryBag:
    """Stub only ROS imports, leaving J07 topic checks, field matching and iteration intact."""
    def __init__(self, on_read=None):
        self.messages, self.topics = [], []
        self.on_read = on_read

    def open(self, storage, converter):
        if not self.topics:
            Path(storage.uri).mkdir()
        elif self.on_read:
            self.on_read(self)

    def create_topic(self, topic):
        self.topics.append(topic)

    def write(self, name, message, stamp):
        self.messages.append((name, message, stamp))

    def get_all_topics_and_types(self):
        return self.topics

    def has_next(self):
        return bool(self.messages)

    def read_next(self):
        return self.messages.pop(0)

    def imports(self):
        def message(**fields):
            return NS(header=NS(frame_id='', stamp=NS(sec=0, nanosec=0)), **fields)

        msg = NS(PerceptionResult=message, TaskDecision=message, HandResult=NS, ObjectResult=NS)
        storage = NS(SequentialReader=lambda: self, SequentialWriter=lambda: self,
                     TopicMetadata=NS, StorageOptions=NS, ConverterOptions=lambda *args: None)
        codec = NS(serialize_message=deepcopy, deserialize_message=lambda data, cls: data)
        return patch.dict(sys.modules, {'rosbag2_py': storage, 'edgevision_interfaces': NS(msg=msg),
                                        'rclpy.serialization': codec})


class FlowBagTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.tracks, self.decisions, self.out = root / 'tracks.jsonl', root / 'decisions.jsonl', root / 'bag'
        self.frames = [frame(A, 0, 10), frame(A, 1, 110), frame(B, 0, 0), frame(B, 1, 50)]
        write(self.tracks, self.frames)
        self.sha = hashlib.sha256(self.tracks.read_bytes()).hexdigest()
        # The decision file deliberately starts with the second video.
        self.tasks = [task(self.frames[3], 'third', 2, self.sha),
                      task(self.frames[1], 'first', 5, self.sha),
                      task(self.frames[1], 'second', 'UNKNOWN', self.sha)]
        write(self.decisions, self.tasks)

    def test_multiple_tasks_follow_each_video_without_changing_source_time(self):
        grouped = flow.read_decisions(self.decisions, self.sha)
        records = list(flow.timeline(self.tracks, grouped))
        self.assertEqual([t - 10**9 for t, _, _ in records], [0, 100, 101, 102, 103, 153, 154])
        self.assertEqual([r['t_ns'] for _, k, r in records if k == 'perception'], [10, 110, 0, 50])
        self.assertTrue(all(r['is_replay'] and r['schema_version'] == 1 for _, _, r in records))
        for index, source in zip((2, 3, 6), (1, 2, 0)):
            _, topic, r = records[index]
            expected = self.tasks[source]
            self.assertEqual((topic, r['status'], r['reason']),
                             ('decision', 'UNKNOWN', 'OFFLINE_PROGRESS_SCORE_CANNOT_CONFIRM_EXECUTION'))
            self.assertTrue(r['has_stream'] and r['has_last_frame'] and not r['has_target'])
            self.assertEqual((r['session'], r['generation'], r['last_frame'], r['last_frame_t_ns']),
                             (expected['session'], 1, 1, expected['last_frame_t_ns']))
            self.assertEqual(json.loads(r['evidence_json']), dict(expected, generation=1))
            self.assertEqual(json.loads(r['input_sha256_json']),
                             dict(video=r['session'], tracks=self.sha, image=expected['image_sha256']))

    def test_synthetic_workload_counts_and_order(self):
        # Synthetic lengths sum to the target sizes. No dataset files are required.
        grouped = {}
        def generate():
            for i in range(77):
                s = f'{i:064x}'
                count = 154 + int(i < 7)
                last = frame(s, count - 1, (count - 1) * 100_000_000)
                grouped[s] = [task(last, f'{i}-{j}', 1, self.sha) for j in range(1 + int(i < 53))]
                for j in range(count):
                    yield frame(s, j, j * 100_000_000)

        previous, counts = 0, Counter()
        with patch.object(flow, 'rows', return_value=generate()):
            for stamp, topic, _ in flow.timeline(self.tracks, grouped):
                self.assertGreater(stamp, previous)
                previous = stamp
                counts[topic] += 1
        self.assertEqual(counts, {'perception': 11865, 'decision': 130})

    def test_bad_decisions_fail_before_writing(self):
        a, b, c = self.tasks
        for change in (dict(prediction=True), dict(prediction=6), dict(prediction='5'),
                       dict(tracks_used=-1), dict(tracks_used=False), dict(image_sha256='bad'),
                       dict(tracks_sha256='0' * 64), dict(status='COMPLETED'), dict(last_frame=0),
                       dict(last_frame_t_ns=0), dict(session='f' * 64), dict(sample_id='first')):
            with self.subTest(change=change):
                write(self.decisions, [dict(a, **change), b, c])
                with self.assertRaises(ValueError):
                    flow.run(self.tracks, self.decisions, self.out)
                self.assertFalse(self.out.exists())
        write(self.decisions, [a])
        with self.assertRaises(ValueError):
            flow.run(self.tracks, self.decisions, self.out)

    def test_bad_timeline(self):
        a, b, c, d = self.frames
        grouped = flow.read_decisions(self.decisions, self.sha)
        for frames in ([], [a, b], [b, c, d], [a, a, b, c, d], [a, b, c, d, a],
                       [a, dict(b, generation=2), c, d], [a, dict(b, frame_id=2), c, d],
                       [a, dict(b, t_ns=10), c, d], [a, dict(b, t_ns=9), c, d]):
            with self.subTest(frames=frames), self.assertRaises(ValueError):
                write(self.tracks, frames)
                list(flow.timeline(self.tracks, grouped))
        huge = frame(A, 1, 2**63 - 1)
        write(self.tracks, [a, huge])
        with self.assertRaisesRegex(ValueError, 'overflow'):
            list(flow.timeline(self.tracks, {A: [task(huge, 'huge', 1, self.sha)]}))

    def test_round_trip_and_no_overwrite(self):
        bag = MemoryBag()
        with bag.imports():
            result = flow.run(self.tracks, self.decisions, self.out)
            self.assertEqual(result, json.loads((self.out / 'verify.json').read_bytes()))
            self.assertEqual(result['counts'], dict(perception=4, decision=3))
            self.assertEqual(result['total'], 7)
            self.assertEqual({t.name for t in bag.topics},
                             {'/edgevision/replay/perception', '/edgevision/replay/decision'})
            self.assertFalse(bag.has_next())
            with self.assertRaisesRegex(ValueError, 'already exists'):
                flow.run(self.tracks, self.decisions, self.out)

    def test_readback_rejects_corruption_without_success_report(self):
        for i, change in enumerate((
                lambda b: b.messages.pop(),
                lambda b: b.messages.append(b.messages[0]),
                lambda b: b.messages.reverse(),
                lambda b: setattr(b.topics[0], 'serialization_format', 'bad'),
                lambda b: setattr(b.messages[0][1], 't_ns', 999),
                lambda b: setattr(b.messages[2][1], 'status', 'COMPLETED'),
                lambda b: setattr(b.messages[2][1], 'evidence_json', '{}'),
                lambda b: self.decisions.write_bytes(self.decisions.read_bytes() + b'\n'))):
            path = self.out.parent / f'bad-{i}'
            with self.subTest(case=i), MemoryBag(change).imports():
                with self.assertRaises(ValueError):
                    flow.run(self.tracks, self.decisions, path)
                self.assertFalse((path / 'verify.json').exists())


if __name__ == '__main__':
    unittest.main()
