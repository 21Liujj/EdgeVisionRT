"""J09 single-flight tests. No computer vision dependencies or model."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import j09_review as review


class Frame:
    shape, dtype = (192, 320, 3), 'uint8'

    def __init__(self, value=1):
        self.value = value

    def copy(self):
        return Frame(self.value)


# Separate process that enforces one input image and the native line protocol.
FAKE = r"""
import json, sys, time
from pathlib import Path
meta = dict(schema_version=1, model='Qwen3-VL-2B-Instruct')
print('log noise')
print('EDGEVISION_VLM_READY', json.dumps(dict(meta, warmup_ok=True)), flush=True)
for raw in sys.stdin.buffer:
    start = time.monotonic_ns()
    request = json.loads(raw)
    user = request['messages'][1]
    image, = user['image_paths']
    assert Path(image).parent == Path(sys.argv[2])
    assert Path(image).read_bytes() == b'jpeg'
    text = json.loads(user['text'])
    reply = dict(meta, success=True, request_id=request['request_id'], text=text,
                 generated_tokens=2, finish_reason='end-of-sequence',
                 started_mono_ns=start, finished_mono_ns=time.monotonic_ns())
    print('EDGEVISION_VLM_RESULT', json.dumps(reply), flush=True)
"""


class Reviews(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        script = self.root/'bridge.py'
        script.write_text(FAKE)
        cfg = self.root/'config.json'
        cfg.write_text(json.dumps(dict(binary=sys.executable, llm=str(script), visual=str(self.root),
                                       plugin=str(self.root))))
        self.work = self.root/'run'
        self.review = review.Review(cfg, self.work, self.root/'model.lock')
        self.addCleanup(self.review.close)

    def submit(self, sid='a', i=0, task='cup', frame=None):
        return self.review.submit(sid, i, frame or Frame(), task, time.monotonic_ns()+10_000_000_000)

    def wait(self):
        done = threading.Event()
        self.review._future.add_done_callback(lambda _: done.set())
        self.assertTrue(done.wait(5), 'worker did not finish')

    def test_busy_snapshot_and_session_epoch(self):
        release = threading.Event()
        seen = []

        def slow(frame, task, deadline):
            release.wait(3)
            seen.append(frame.value)
            return 'Y', 2

        with patch.object(self.review._native, 'infer', side_effect=slow):
            frame = Frame(3)
            self.assertTrue(self.submit(frame=frame))
            frame.value = 9
            self.assertFalse(self.submit(i=2))
            self.assertEqual(self.review.poll('b'), [])
            self.assertEqual(self.review.poll('a'), [])
            release.set()
            self.wait()
            self.assertEqual(self.review.poll('a'), [])
        self.assertEqual(seen, [3])
        s = self.review.close()
        self.assertEqual((s['accepted'], s['busy'], s['stale'], s['delivered']), (1, 1, 1, 0))

    def test_expiration_at_completion_and_at_delivery(self):
        with patch.object(self.review._native, 'infer', side_effect=[None, ('UNKNOWN', 2)]):
            self.assertTrue(self.submit())
            self.wait()
            self.assertEqual(self.review.poll('a'), [])
            self.assertTrue(self.submit(i=1))
            self.wait()
            with patch.object(review.time, 'monotonic_ns', return_value=time.monotonic_ns()+20_000_000_000):
                self.assertEqual(self.review.poll('a'), [])
        s = self.review.close()
        self.assertEqual((s['expired'], s['completed'], s['delivered']), (2, 1, 0))

    def test_real_process_reused_and_bad_text_rejected(self):
        encoded = SimpleNamespace(nbytes=4, tobytes=lambda: b'jpeg')
        cv = SimpleNamespace(imencode=lambda *args: (True, encoded))
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, cv2=cv))
            if os.name == 'nt':
                # Windows select only supports sockets. The stub always replies.
                stack.enter_context(patch.dict(sys.modules, fcntl=MagicMock()))
                stack.enter_context(patch.object(review.select, 'select', return_value=([1], [], [])))
            for i, (text, expected) in enumerate([('1', 'Y'), ('0', 'N'), ('UNKNOWN', 'UNKNOWN')]):
                self.assertTrue(self.submit(i=i, task=text))
                self.wait()
                row, = self.review.poll('a')
                self.assertEqual((row['session'], row['frame_id'], row['answer']), ('a', i, expected))
                self.assertLess(row['finished_ns'], row['deadline_ns'])
                self.assertEqual(self.review.poll('a'), [])
                self.assertEqual(list(self.work.iterdir()), [])
            self.assertTrue(self.submit(task='[1]'))
            self.wait()
            self.assertEqual(self.review.poll('a'), [])
            stats = self.review.close()
        self.assertEqual((stats['starts'], stats['delivered'], stats['errors']), (1, 3, 1))
        self.assertIsNone(self.review._native.guard)
        self.assertEqual(list(self.work.iterdir()), [])

    def test_lock_contention_no_child(self):
        lock = MagicMock()
        lock.flock.side_effect = BlockingIOError()
        with patch.dict(sys.modules, fcntl=lock, cv2=MagicMock()), patch.object(subprocess, 'Popen') as popen:
            self.assertTrue(self.submit())
            self.wait()
            self.assertEqual(self.review.poll('a'), [])
            popen.assert_not_called()
        self.assertEqual(self.review.close()['lock_busy'], 1)
        self.assertIsNone(self.review._native.guard)

    def test_invalid_deadline_and_close_during_startup(self):
        self.assertFalse(self.review.submit('a', 1, Frame(), 'cup', time.monotonic_ns()))
        proc = MagicMock()
        timeout = subprocess.TimeoutExpired('bridge', .5)
        proc.wait.side_effect = [timeout, timeout, 0]
        started = threading.Event()

        def paused(*args):
            started.set()
            self.review._native.stop.wait(3)
            raise review._Closing()

        with patch.dict(sys.modules, fcntl=MagicMock(), cv2=MagicMock()), \
                patch.object(subprocess, 'Popen', return_value=proc) as popen, \
                patch.object(self.review._native, '_record', side_effect=paused):
            self.assertTrue(self.submit())
            self.assertTrue(started.wait(3))
            stats = self.review.close()
            self.assertFalse(popen.call_args.kwargs['shell'])
        proc.kill.assert_called_once()
        proc.terminate.assert_called_once()
        self.assertEqual((stats['cancelled'], stats['rejected']), (1, 1))
        self.assertFalse(self.submit())


if __name__ == '__main__':
    unittest.main()
