"""J02 maths and I/O on synthetic views with known K, D and pose. Not real-camera accuracy."""
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'tools'))
try:
    import cv2
    import numpy as np
    import j02_calibrate as j02
except ImportError as error:
    print(f'SKIP: {error}')
    raise SystemExit(77)

SIZE = (640, 360)
K = np.array([[520.0, 0, 316.0], [0, 522.0, 183.0], [0, 0, 1]])
D = np.array([-0.21, 0.08, 0.0012, -0.0008, -0.01])
ROWS, COLS, SQUARE = 6, 9, 25.0
MODE = {'width': 640, 'height': 360, 'fourcc': 'YUYV', 'fps': 30}


def rays():
    """Exact camera rays for a 2x supersampled distorted image (pixel-centre convention)."""
    xs = (np.arange(SIZE[0] * 2) - 0.5) / 2
    ys = (np.arange(SIZE[1] * 2) - 0.5) / 2
    grid = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 1, 2)
    normalized = cv2.undistortPoints(grid, K, D).reshape(-1, 2)
    return np.hstack([normalized, np.ones((len(normalized), 1))])


RAYS = rays()


def render(rotation_deg, translation, texture):
    """Plane z=0 of a board frame centred on the board; texture(X, Y) gives gray values."""
    rvec = np.radians(rotation_deg)
    r, _ = cv2.Rodrigues(rvec)
    t = np.asarray(translation, float)
    normal = r[:, 2]
    scale = (normal @ t) / (RAYS @ normal)
    local = (RAYS * scale[:, None] - t) @ r
    image = np.where(scale > 0, texture(local[:, 0], local[:, 1]), 110).astype(np.uint8)
    return cv2.resize(image.reshape(SIZE[1] * 2, SIZE[0] * 2), SIZE, interpolation=cv2.INTER_AREA), rvec, t


def chessboard(x, y):
    width, height = (COLS + 1) * SQUARE, (ROWS + 1) * SQUARE
    u, v = x + width / 2, y + height / 2
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    border = (u >= -SQUARE) & (u < width + SQUARE) & (v >= -SQUARE) & (v < height + SQUARE)
    black = ((np.floor(u / SQUARE) + np.floor(v / SQUARE)) % 2) == 0
    return np.where(inside & black, 20, np.where(border, 235, 110))


POSES = [((0, 0, 0), (0, 0, 480)), ((25, 0, 0), (-130, -60, 520)), ((-25, 0, 0), (130, 60, 520)),
         ((0, 30, 0), (-140, 50, 560)), ((0, -30, 0), (140, -50, 560)), ((20, 20, 5), (110, 70, 500)),
         ((-20, 25, -5), (-110, -70, 500)), ((15, -25, 10), (120, -60, 540)), ((-15, -20, -10), (-120, 65, 540)),
         ((30, 10, 0), (0, 60, 470)), ((-30, -10, 0), (0, -60, 470)), ((10, 35, 0), (60, 0, 600))]


class CalibrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = pathlib.Path(cls.tmp.name)
        images = cls.root / 'images'
        images.mkdir()
        for n, (rotation, translation) in enumerate(POSES):
            image, _, _ = render(rotation, translation, chessboard)
            cv2.imwrite(str(images / f'{n:02d}.png'), image)
        cv2.imwrite(str(images / 'blank.png'), np.full((360, 640), 128, np.uint8))
        cv2.imwrite(str(images / 'small.png'), np.zeros((240, 320), np.uint8))
        cls.report = j02.calibrate(sorted(images.iterdir()), ROWS, COLS, SQUARE, SIZE, {'03.png', '08.png'},
                                   cls.root / 'intrinsics', MODE)
        cls.calibration = j02.load_calibration(cls.root / 'intrinsics/calibration.yaml')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_recovers_known_intrinsics_and_holdout(self):
        k = np.array(self.report['camera_matrix'])
        self.assertLess(abs(k[0, 0] / K[0, 0] - 1), 0.01)
        self.assertLess(abs(k[1, 1] / K[1, 1] - 1), 0.01)
        self.assertLess(np.abs(k[:2, 2] - K[:2, 2]).max(), 3)
        self.assertLess(self.report['holdout_rms_px'], 0.3)
        splits = {v['name']: v['split'] for v in self.report['views']}
        self.assertEqual((splits['03.png'], splits['08.png'], splits['00.png']), ('holdout', 'holdout', 'fit'))

    def test_failures_are_reported_not_dropped(self):
        self.assertEqual(self.report['rejected']['blank.png'], 'CORNERS_NOT_FOUND')
        self.assertTrue(self.report['rejected']['small.png'].startswith('SIZE_MISMATCH'))

    def desk_points(self, names_world):
        # Camera looking down at the desk, tilted 40 degrees; desk origin under the view centre.
        r, _ = cv2.Rodrigues(np.radians((-40.0, 0, 0)))
        t = np.array([0.0, 20.0, 600.0])
        points = []
        for name, x, y in names_world:
            pixel, _ = cv2.projectPoints(np.array([[x, y, 0.0]]), cv2.Rodrigues(r)[0], t, K, D)
            u, v = pixel.ravel()
            points.append({'name': name, 'u': float(u), 'v': float(v), 'x_mm': x, 'y_mm': y})
        return points

    def test_desk_homography_holdout_and_refusals(self):
        fit = self.desk_points([('a', -200, -120), ('b', 200, -120), ('c', 200, 120), ('d', -200, 120),
                                ('e', 0, 0)])
        holdout = self.desk_points([('h1', -100, 60), ('h2', 120, -80), ('h3', 40, 90), ('far', 290, 160)])
        desk, report = j02.fit_desk(self.calibration, fit, holdout, self.root / 'desk')
        self.assertEqual((report['holdout_points'], report['holdout_valid']), (4, 3))
        self.assertLess(report['max_mm'], 1.5)
        u, v = holdout[0]['u'], holdout[0]['v']
        reason = lambda **kw: j02.locate(self.calibration, desk, kw.pop('u', u), kw.pop('v', v),
                                         kw.pop('plane', 'yes'), **kw)['reason']
        self.assertEqual(reason(plane='no'), 'OFF_PLANE')
        self.assertEqual(reason(plane='unknown'), 'PLANE_CONTACT_UNKNOWN')
        self.assertEqual(reason(size=(1280, 720)), 'IMAGE_SIZE_MISMATCH')
        self.assertEqual(reason(mode={**MODE, 'fps': 15}), 'CAMERA_MODE_MISMATCH')
        self.assertEqual(reason(u=2.0, v=2.0), 'OUTSIDE_CALIBRATED_REGION')
        self.assertEqual(reason(u=700.0), 'PIXEL_OUTSIDE_IMAGE')
        changed = dict(self.calibration, sha256='other')
        self.assertEqual(j02.locate(changed, desk, u, v, 'yes')['reason'], 'CALIBRATION_CHANGED')
        self.assertEqual(j02.verify(self.calibration, desk, holdout[:3], 3)['status'], 'VALID')
        moved = [dict(p, u=p['u'] + 12) for p in holdout[:3]]
        self.assertEqual(j02.verify(self.calibration, desk, moved, 3)['status'], 'INVALIDATE')

    def test_degenerate_fit_points_are_rejected(self):
        line = self.desk_points([('a', -200, 0), ('b', -100, 0), ('c', 0, 0), ('d', 100, 0.5)])
        three = self.desk_points([('a', -200, -100), ('b', 0, -100), ('c', 200, -100), ('d', 0, 100)])
        for points in (line, three, line[:3]):
            with self.assertRaisesRegex(ValueError, 'DEGENERATE'):
                j02.fit_desk(self.calibration, points, [], self.root / 'never')

    def test_marker_pose_on_rendered_square(self):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        pattern = cv2.aruco.generateImageMarker(dictionary, 7, 600)
        side = 60.0

        def texture(x, y):
            u = np.floor((x / side + .5) * 600).astype(int)
            v = np.floor((y / side + .5) * 600).astype(int)  # board y points down in this renderer
            inside = (u >= 0) & (u < 600) & (v >= 0) & (v < 600)
            white = (np.abs(x) < side) & (np.abs(y) < side)
            return np.where(inside, pattern[np.clip(v, 0, 599), np.clip(u, 0, 599)], np.where(white, 255, 110))

        image, _, t = render((25, -15, 0), (20, -10, 300), texture)
        result = j02.marker_pose(self.calibration, image, side, 'DICT_4X4_50', 7)
        self.assertTrue(result['valid'], result)
        self.assertLess(np.linalg.norm(np.array(result['best']['tvec_mm']) - t), 6)
        self.assertEqual(j02.marker_pose(self.calibration, image, side, 'DICT_4X4_50', 8)['reason'],
                         'MARKER_NOT_FOUND')


if __name__ == '__main__':
    unittest.main()
