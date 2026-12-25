"""J03 ROI inverse mapping and One Euro behaviour (no model)."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'perception'))
try:
    import numpy as np
    from edgevision_perception.one_euro import OneEuro
    from edgevision_perception.roi import Roi, upright_angle
except ImportError as error:
    print(f'SKIP: {error}')
    raise SystemExit(77)


class RoiTest(unittest.TestCase):
    def test_round_trip_and_centre_for_rotation_and_mirror(self):
        points = np.array([[100.0, 80.0], [141.0, 90.0], [97.5, 33.25]])
        for angle in (0, 30, -115):
            for mirror in (False, True):
                roi = Roi.from_box([60, 40, 140, 100], 256, 256, angle_deg=angle, mirror=mirror)
                np.testing.assert_allclose(roi.to_source(roi.to_crop(points)), points, atol=1e-9)
                np.testing.assert_allclose(roi.to_crop([[100, 70]]), [[128, 128]], atol=1e-9)

    def test_crop_pixels_agree_with_point_mapping(self):
        image = np.zeros((200, 300), np.uint8)
        image[58:63, 168:173] = 255
        for mirror in (False, True):
            roi = Roi(150, 80, 100, 100, 200, 200, angle_deg=25, mirror=mirror)
            crop = roi.crop(image)
            x, y = np.round(roi.to_crop([[170, 60]])[0]).astype(int)
            self.assertEqual(crop[y, x], 255)

    def test_upright_angle_points_fingers_up(self):
        wrist, mcp = (50, 50), (80, 50)  # fingers to the right
        roi = Roi(65, 50, 60, 60, 100, 100, angle_deg=upright_angle(wrist, mcp))
        w, m = roi.to_crop([wrist, mcp])
        self.assertAlmostEqual(w[0], m[0], places=6)
        self.assertLess(m[1], w[1])

    def test_invalid_box_is_rejected(self):
        with self.assertRaises(ValueError):
            Roi.from_box([10, 10, 10, 20], 256, 256)


class OneEuroTest(unittest.TestCase):
    def test_reduces_jitter_and_resets_after_gap_or_invalid(self):
        rng = np.random.default_rng(0)
        f = OneEuro(min_cutoff=1.0, beta=0.0, max_gap_s=0.2)
        noisy = 10 + rng.normal(0, 1, (60, 1, 2))
        out = np.array([f(n / 30, p) for n, p in enumerate(noisy)])
        self.assertLess(out[10:].std(), noisy[10:].std() / 2)
        jumped = np.array([[100.0, 100.0]])
        np.testing.assert_allclose(f(5.0, jumped), jumped)  # long gap: no stale state
        f(5.033, jumped + 50, valid=[False])
        np.testing.assert_allclose(f(5.5, jumped + 80), jumped + 80)

    def test_time_must_advance(self):
        f = OneEuro()
        f(1.0, [[0.0, 0.0]])
        with self.assertRaises(ValueError):
            f(1.0, [[1.0, 1.0]])


if __name__ == '__main__':
    unittest.main()
