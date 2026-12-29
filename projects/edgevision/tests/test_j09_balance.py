"""J09 fixed releases, fallback, end-of-period accounting and trace validation."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from j09_balance import compare, simulate
from j09_mixed import BALANCE_ORDER, HZ, Scheduler, schedule
from j09_object_score import decode

PERIODS = schedule(True)
COST = dict(detect=10600000, depth=20000, ego=2200000, dock=4200000,
            pose=10800000, hand=10500000, relative=5900000, segment=25100000)


def fixture():
    samples = {(task, i): (COST[task], int(task == 'relative'))
               for task, period in PERIODS.items() for i in range(0, 120, period)}
    runs = []
    for policy in BALANCE_ORDER:
        item = simulate(PERIODS, COST, 120, samples, policy)
        runs.append(dict(item, available_kib=[1024]*20, outputs_sha256='a'*64))
    return dict(balance_trial=True, hz=HZ, frames=120, periods=PERIODS, rgbd=False,
                binaries={'relative': 'f'*64}, shape=[192, 320, 3], code={}, cost_ns=COST,
                source_sha256='b'*64, runs=runs)


class BalanceTests(unittest.TestCase):
    def test_narrow_policy(self):
        for periods in (schedule(False), dict(PERIODS, relative=3), dict(PERIODS, hand=3)):
            self.assertRaises(ValueError, Scheduler, periods, 'balanced', HZ, COST)

    def test_alternate_both_segment_phases(self):
        plan = Scheduler(PERIODS, 'balanced', HZ, dict.fromkeys(PERIODS, 1))
        winners = []
        for i in range(24):
            plan.issue(i)
            order = []
            while True:
                job = plan.take(plan.tick(i))
                if job is None:
                    break
                t, r, deadline = job
                self.assertEqual((r, deadline), (i, plan.tick(i+PERIODS[t])))
                order.append(t)
            self.assertEqual(order[:2], ['detect', 'depth'])
            if i % 6 == 0:
                self.assertEqual(order[2:4], ['ego', 'relative'])
                winners.append(order[4])
                self.assertEqual(set(order[4:6]), {'hand', 'pose'})
                self.assertEqual(order[6], 'dock')
        self.assertEqual(winners, ['pose', 'hand', 'hand', 'pose'])
        self.assertFalse(plan.pending)

    def test_late_dock_keeps_true_deadline(self):
        plan = Scheduler(PERIODS, 'balanced', HZ, COST)
        for i in range(3):
            plan.issue(i)
            seen = []
            while True:
                job = plan.take(plan.tick(i+1))
                if not job:
                    break
                seen.append(job)
            if i == 2:
                self.assertIn(('dock', 0, plan.tick(3)), seen)
            else:
                self.assertEqual(plan.pending['dock'], 0)

    def test_no_reserved_idle_slot(self):
        plan = Scheduler(PERIODS, 'balanced', HZ, COST)
        plan.issue(0)
        for _ in range(3):
            plan.take(0)
        # No room for relative or a human task. The smaller dock request can run.
        self.assertEqual(plan.take(28000000), ('dock', 0, plan.tick(3)))

    def test_tradeoff_and_incomplete_reports(self):
        good = fixture()
        out = compare([good], False)
        a, b = out['depth_first'], out['balanced']
        for task in PERIODS:
            self.assertEqual(a[task]['requested'], b[task]['requested'])
            self.assertEqual(b[task]['requested'], b[task]['on_time'])
        for task in ('hand', 'pose'):
            self.assertGreater(b[task]['first_tick'], a[task]['first_tick'])
        self.assertLess(b['dock']['first_tick'], a['dock']['first_tick'])
        self.assertEqual(b['relative']['first_tick'], 40)
        self.assertRaises(ValueError, compare, [good], True)
        self.assertRaisesRegex(ValueError, 'duplicate', compare, [good, good], False)
        for case in ('input', 'summary', 'deadline', 'order', 'digest'):
            bad = deepcopy(good)
            run = bad['runs'][1]
            if case == 'input':
                bad['source_sha256'] = 'a'*64
                row = list(run['trace'][0])
                row[3] += 1
                run['trace'][0] = row
            elif case == 'summary':
                run['timeliness']['hand']['first_tick'] += 1
            elif case == 'deadline':
                row = list(run['trace'][0])
                row[5] += 1
                run['trace'][0] = row
            elif case == 'order':
                run['policy'] = 'depth_first'
            else:
                run['outputs_sha256'] = 'c'*64
            self.assertRaises(ValueError, compare, [good, bad], False)

    def test_archived_costs(self):
        root = Path(__file__).resolve().parents[1]/'evidence/2026-12-28/visual'
        paths = [root/f'depth-{name}.json' for name in ('trial', 'repeat')]
        if not all(p.is_file() for p in paths):
            self.skipTest('optional frozen traces not installed')
        out = compare([decode(p.read_bytes()) for p in paths], True)
        for policy, expected in [('depth_first', (0, 4, 80, 160)), ('balanced', (41, 34, 80, 89))]:
            self.assertEqual(tuple(out[policy][t]['first_tick'] for t in
                                   ('pose', 'hand', 'relative', 'dock')), expected)


if __name__ == '__main__':
    unittest.main()
