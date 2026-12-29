import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from j01_dfl_replay import BASE, COUNT, INPUT, ORDER, REPEATS, compare, timing, verify


def fixture():
    peak = dict(score=.12, xywh=[1, 2, 3, 4], winner=41)
    a = dict(cup_peak=peak, bottle_peak=peak, cup=0, bottle=0)
    rows = [dict(id=str(i), mixed=copy.deepcopy(a), dfl=copy.deepcopy(a)) for i in range(COUNT)]
    trials = [dict(arm=arm, elapsed_ns=200000000, cpu_ns=10000,
                   times_ns=[200000]*(COUNT*REPEATS), output='c'*64,
                   power=[[-100, 5000, 1000], [100000000, 5000, 1000], [200000000, 5000, 1000]],
                   joules=1.) for arm in ORDER]
    return dict(input_set=INPUT, mixed=BASE, dfl='d'*64, rows=rows, trials=trials,
                agreement=compare(rows), timing=timing(trials))


class DflReplayTest(unittest.TestCase):
    def test_loss_and_gain(self):
        data = fixture()
        verify(data)
        rows = data['rows']
        rows[0]['mixed']['cup'] = 1
        rows[1]['dfl']['cup'] = 1
        rows[1]['dfl']['cup_peak']['xywh'][0] = 2
        a = compare(rows)['cup']
        self.assertEqual((a['lost'], a['added'], a['changed_xywh'], a['neither']), (1, 1, 1, 75))
        with self.assertRaises(ValueError):
            verify(data)

    def test_energy_and_units(self):
        data = fixture()
        self.assertAlmostEqual(data['timing']['dfl']['joules_per_call'], 1/(COUNT*REPEATS))
        self.assertEqual(data['timing']['mixed']['p99_ms'], [.2, .2])
        data['trials'][0]['power'][-1][0] -= 1
        with self.assertRaises(ValueError):
            verify(data)

    def test_reject_bad_order_time_and_digest(self):
        for key, value in [('arm', 'dfl'), ('elapsed_ns', 100000000),
                           ('times_ns', [10]), ('joules', -1), ('output', 'e'*64)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                data = fixture()
                data['trials'][0][key] = value
                verify(data)

    def test_duplicate_frame(self):
        rows = fixture()['rows']
        rows[1]['id'] = rows[0]['id']
        with self.assertRaises(ValueError):
            compare(rows)


if __name__ == '__main__':
    unittest.main()
