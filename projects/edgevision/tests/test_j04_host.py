"""Small J04 checks without model weights, cameras or network access."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import j04_host as host
import j04_host_data as data

BOTTLE = [39, .16, 20, 10, 27, 21]
CUP = [41, .23, 10, 10, 27, 30]
STRONG = [41, .30, 10, 10, 27, 30]


class CandidateTest(unittest.TestCase):
    def test_holdout_isolation(self):
        data.separate(data.TEST)
        self.assertEqual(sum(x[1] for x in data.TEST.values()), 2151)
        category, n, view, meta, video = data.source.PILOT[273]
        alt = view.replace('_2_left', '_1_left')
        with self.assertRaisesRegex(ValueError, 'reused'):
            data.separate({800: (category, n, alt, meta, (0, 123, 'a'*64))})
        with self.assertRaisesRegex(ValueError, 'reused'):
            data.separate({800: (category, n, '999999_exterior_image_1_left', meta, video)})

    def test_pool_and_causality(self):
        rows = {(i, f): {'boxes': [BOTTLE, CUP, STRONG, [40, .2, 1, 2, 3, 4]]}
                for i in [1, 2] for f in [0, 1]}
        features = list(host.frames(rows))
        self.assertEqual(features[0][1:4], ([STRONG], BOTTLE, [BOTTLE, CUP]))
        self.assertEqual(features[0][4][0, 4], 0)
        self.assertEqual(features[1][4][0, 4], 1)
        self.assertEqual(features[2][4][0, 4], 0)
        self.assertEqual(features[0][4][1, 6], 1)
        rows[1, 1]['boxes'] = []
        np.testing.assert_equal(features[0][4], next(host.frames(rows))[4])

    def test_frame_cost_and_ranking(self):
        rows = {(1, i): {'boxes': [BOTTLE, CUP]} for i in range(10)}
        truth = {k: BOTTLE[2:] for k in rows}
        episodes = {1: {'class_id': 39, 'category': 'bottle'}}
        phases = {k: 'pick' if k[1] < 6 else 'place' for k in rows}
        model = host.fit(rows, episodes, truth)
        self.assertEqual(model['gains'], 10)
        result = host.evaluate(rows, episodes, truth, phases, model)
        scores = result['aggregate']
        self.assertEqual(scores['score']['added'], scores['ranked']['added'])
        self.assertEqual(scores['ranked']['won_vs_score'], 10)
        self.assertEqual(scores['score']['longest_miss_frames'], 10)
        self.assertEqual(result['by_phase']['pick']['base']['longest_miss_frames'], 6)
        self.assertEqual(result['by_phase']['place']['base']['longest_miss_frames'], 4)
        with self.assertRaisesRegex(ValueError, 'coverage'):
            host.evaluate(rows, episodes, {}, phases, model)

    def test_longest_run_resets(self):
        missed = ('pick', False, False, False, False, False)
        seq = [(0, 0, *missed), (0, 1, *missed), (0, 3, *missed), (1, 0, *missed)]
        self.assertEqual(host.summary(seq)['longest_miss_frames'], 2)

    def test_no_proposal_or_leak(self):
        rows = {(0, 0): {'boxes': [STRONG]}}
        with self.assertRaisesRegex(ValueError, 'both'):
            host.fit(rows, {0: {'class_id': 41}}, {(0, 0): STRONG[2:]})
        self.assertEqual(next(host.blind(rows, {}))[1], [STRONG])
        self.assertIsNone(next(host.blind(rows, {}))[2]['ranked'])

    def test_archived_fit_and_holdout(self):
        root = Path(__file__).resolve().parents[1] / 'evidence' / '2026-12-30'
        raw = (root/'j04-host-fit.json').read_bytes().replace(b'\r\n', b'\n')
        fit = host.decode(raw)
        test = host.decode((root/'j04-host-holdout.json').read_bytes())
        self.assertEqual(test['fit_sha256'], host.sha(raw))
        self.assertEqual(test['data']['boxes_sha256'], data.BOX_SHA256)
        self.assertEqual(test['run']['videos'], {v[4][2]: v[1] for v in data.TEST.values()})
        self.assertEqual(test['run']['model'], host.MODEL)
        self.assertGreater(test['run']['first_frame_kernels']['CUDAExecutionProvider'], 0)
        self.assertEqual(test['by_class'], host.class_breakdown(test['results']))
        for group in test['by_class'].values():
            self.assertEqual(group['frames'], group['pool_misses'] +
                             group['ranked_missed_available'] + group['hits']['ranked'])
        for result, expected in [(fit['host'], 3069), (fit['jetson'], 3069), (test['results'], 2151)]:
            total = result['aggregate']
            self.assertEqual(total['base']['frames'], expected)
            episodes = list(result['by_episode'].values())
            self.assertEqual(sum(e['oracle_pool_hits'] for e in episodes), result['oracle_pool_hits'])
            for mode, stats in total.items():
                self.assertEqual(stats['hits'], total['base']['hits'] + stats['gains'])
                self.assertEqual(stats['hits'], total['score']['hits'] + stats['won_vs_score']
                                 - stats['lost_vs_score'])
                self.assertEqual(stats['longest_miss_frames'],
                                 max(e['modes'][mode]['longest_miss_frames'] for e in episodes))
                for key, val in stats.items():
                    if key != 'longest_miss_frames':
                        self.assertEqual(val, sum(e['modes'][mode][key] for e in episodes))
                        self.assertEqual(val, sum(p[mode][key] for p in result['by_phase'].values()))
            self.assertEqual(total['score']['added'], total['ranked']['added'])
            self.assertLessEqual(total['ranked']['hits'], result['oracle_pool_hits'])
            if 'conditional_crop' in result:
                cost = result['conditional_crop']
                self.assertEqual(cost['crop_gains'], total['union10']['hits'] - total['weak10']['hits'])
                self.assertEqual(cost['crop_candidates'], total['union10']['added'] - total['weak10']['added'])


if __name__ == '__main__':
    unittest.main()
