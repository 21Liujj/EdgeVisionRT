"""Synthetic IoU-0.5 COCOeval records and held-image accounting, without inference."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import j01_ptq_pairs as p


class PairedTest(unittest.TestCase):
    def test_strict_score_and_size_edges(self):
        self.assertEqual([p.band(s) for s in (.0011, .2, .2001, .25, .2501, 1)], list('LLNNHH'))
        self.assertEqual([p.size(s) for s in (1023, 1024, 9215.9, 9216)],
                         ['small', 'medium', 'medium', 'large'])
        for bad in (True, .001, 1.1, float('nan')):
            self.assertRaises(ValueError, p.band, bad)
        for bad in (False, 0, -1, float('inf')):
            self.assertRaises(ValueError, p.size, bad)

    def test_crowd_duplicate_and_wrong_area(self):
        # COCOeval allows two detections to reuse the same ignored crowd GT.
        e = dict(gtIds=[1, 2, 3, 4], gtIgnore=[0, 0, 0, 1], maxDet=100, aRng=[0, 1e10],
                 dtScores=[.95, .9, .8, .5, .25, .11],
                 dtMatches=[[1, 4, 4, 0, 2, 0]], dtIgnore=[[0, 1, 1, 0, 0, 0]])
        scores, counts = p.matches([None, e, dict(e, aRng=[0, 1024])], [0, 1e10])
        self.assertEqual(scores, {1: 'H', 2: 'N', 3: '-'})
        self.assertEqual(counts, dict(above=4, ignored=2, false_positive=1))
        bad = deepcopy(e)
        bad['dtMatches'][0][-1] = 1
        self.assertRaises(ValueError, p.matches, [bad], [0, 1e10])
        self.assertRaises(ValueError, p.matches, [e, e], [0, 1e10])

    def test_same_image_gains_do_not_cancel_losses(self):
        images = [(15, [['small', 'cup', 'HHHHN'], ['large', 'other', '----H']]),
                  (17, [['medium', 'bottle', '---HL'], ['small', 'cup', 'HHHHH']]),
                  (18, [])]
        result = p.compare(images, list(p.OUTPUTS), 'fp16', 'mixed')
        self.assertEqual(result['changed_images_id_lost_gained'], [[15, 1, 1], [17, 1, 0]])
        self.assertEqual(result['all']['lost_to'], dict(N=1, L=1, **{'-': 0}))
        self.assertEqual(result['all']['gained_from']['-'], 1)
        self.assertEqual((result['small']['gt'], result['medium']['gt'], result['large']['gt']),
                         (2, 1, 1))
        self.assertEqual((result['cup']['before'], result['cup']['after']), (2, 1))
        self.assertEqual(result['bottle']['lost'], 1)

    def test_held_accounting_and_extra_candidate(self):
        frozen = p.decode(p.FROZEN.read_bytes())
        images = [[i, []] for i in sorted(frozen['split']['held'])]
        images[0][1].append(['small', 'cup', 'HHNH-H'])
        names = list(p.OUTPUTS)+['candidate']
        runs = {}
        for j, name in enumerate(names):
            pin = frozen['eval']['fp16' if name == 'candidate' else name]
            runs[name] = dict(model=pin['model'], metrics=pin['metrics'], ignored=0,
                              false_positive=1, above=1+int(images[0][1][0][2][j] == 'H'),
                              predictions_sha256='f'*64, outputs_sha256=p.OUTPUTS.get(name, 'e'*64))
        report = dict(order=names, images=images, runs=runs, note=p.NOTE,
                      truth=frozen['eval']['fp16']['truth'], subset_sha256='0'*64)
        summary = p.summarize(report, frozen)
        self.assertEqual(summary['mixed_to_candidate']['all']['gained'], 1)
        self.assertEqual(summary['fp16_to_candidate']['all']['both'], 1)
        self.assertEqual(summary['float13_to_qdq']['small']['lost_to']['N'], 1)
        for error in ('missing', 'counts', 'pin', 'opset', 'threshold'):
            bad = deepcopy(report)
            if error == 'missing':
                bad['images'].pop()
            elif error == 'counts':
                bad['runs']['mixed']['ignored'] = 10
            elif error == 'pin':
                bad['runs']['qdq']['outputs_sha256'] = '0'*64
            elif error == 'opset':
                bad['images'][0][1][0][2] = 'H-NH-H'
            else:
                bad['note'] = 'changed threshold'
            self.assertRaises(ValueError, p.summarize, bad, frozen)


if __name__ == '__main__':
    unittest.main()
