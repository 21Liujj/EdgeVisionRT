from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from j06_clock_report import summarize


class Windows(unittest.TestCase):
    def test_reset_and_incomplete(self):
        s = dict(generation=1, session_id=9, hello_ms=10, hello_to_ack_ms=7,
                 accepted_pairs=4, first_associated_ms=518)
        p = [dict(generation=1, session_id=9, t1_us=t, t4_us=t+9000)
             for t in (100000, 300000, 500000, 1500000)]
        new = dict(s, generation=2, session_id=10, accepted_pairs=1, first_associated_ms=None)
        p.append(dict(generation=2, session_id=10, t1_us=2000000, t4_us=2009000))
        a, b = summarize(dict(raw_chunks_available=True, sessions=[s, new], accepted_pairs=p))
        self.assertEqual(a['hello_to_assoc_ms'], 508)
        self.assertEqual(a['first_to_third_us'], 409000)
        self.assertEqual(a['first_three_intervals_us'], [200000, 200000, 1000000])
        self.assertTrue(a['usable_window'])
        self.assertIsNone(b['first_to_third_us'])
        self.assertFalse(b['usable_window'])

    def test_reject_legacy(self):
        with self.assertRaises(ValueError):
            summarize(dict(raw_chunks_available=False))


if __name__ == '__main__':
    unittest.main()
