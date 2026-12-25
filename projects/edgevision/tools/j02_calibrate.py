#!/usr/bin/env python3
"""J02 camera calibration and desk-plane localisation (offline, re-runnable).

Pixel convention: raw (distorted) image pixels, pixel centres at integer
coordinates, origin top-left, u right, v down. The desk homography maps
UNDISTORTED pixels (cv2.undistortPoints with P=K) to desk millimetres.
Only points asserted to lie on the desk plane get millimetre coordinates.

  capture    one still plus camera mode metadata
  board      printable chessboard PNG (measure the printed square afterwards)
  intrinsics fit K/D on fit views, score held-out views
  desk       fit pixel->mm homography, score independent check points
  locate     one pixel to desk mm, or a refusal reason
  verify     re-check points against a desk model; non-zero exit means invalidate
  marker     ArUco pose with known side (IPPE, both solutions reported)
"""
import argparse
import csv
import json
import math
import pathlib
import time

import cv2
import numpy as np

from yolo_reference import save, sha

MODEL = 'opencv_pinhole_radtan5'
MIN_FIT_VIEWS = 6
REGION_MARGIN_PX = 8.0


def nearest_rank(values, p):
    ordered = sorted(values)
    return ordered[max(1, math.ceil(p * len(ordered))) - 1] if ordered else 'NA'


def board_points(rows, cols, square_mm):
    grid = np.zeros((rows * cols, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    return grid


def find_corners(gray, rows, cols):
    found, corners = cv2.findChessboardCornersSB(gray, (cols, rows), flags=cv2.CALIB_CB_NORMALIZE_IMAGE |
                                                 cv2.CALIB_CB_ACCURACY)
    if not found:
        return None
    corners = corners.reshape(-1, 2).astype(np.float32)
    # Fix the 180-degree ambiguity of symmetric detections: first corner nearer the top-left.
    if corners[0].sum() > corners[-1].sum():
        corners = corners[::-1].copy()
    return corners


def reprojection(obj, img, rvec, tvec, k, d):
    projected, _ = cv2.projectPoints(obj, rvec, tvec, k, d)
    errors = np.linalg.norm(projected.reshape(-1, 2) - img, axis=1)
    return float(np.sqrt(np.mean(errors ** 2))), float(errors.max()), projected.reshape(-1, 2)


def calibrate(images, rows, cols, square_mm, size, holdout, out, mode):
    """images: list of paths; holdout: set of file names kept out of fitting."""
    out.mkdir(parents=True, exist_ok=False)
    (out / 'overlay').mkdir()
    obj = board_points(rows, cols, square_mm)
    views, rejected = [], {}
    for path in images:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            rejected[path.name] = 'UNREADABLE'
            continue
        if (image.shape[1], image.shape[0]) != size:
            rejected[path.name] = f'SIZE_MISMATCH {image.shape[1]}x{image.shape[0]} != {size[0]}x{size[1]}'
            continue
        corners = find_corners(image, rows, cols)
        if corners is None:
            rejected[path.name] = 'CORNERS_NOT_FOUND'
            continue
        views.append({'name': path.name, 'sha256': sha(path), 'corners': corners, 'path': path,
                      'split': 'holdout' if path.name in holdout else 'fit'})
    fit = [v for v in views if v['split'] == 'fit']
    held = [v for v in views if v['split'] == 'holdout']
    if len(fit) < MIN_FIT_VIEWS:
        save(out / 'report.json', {'status': 'FAIL', 'reason': f'NEED_{MIN_FIT_VIEWS}_FIT_VIEWS have={len(fit)}',
                                   'rejected': rejected})
        raise SystemExit(f'NOT_ENOUGH_FIT_VIEWS {len(fit)}; rejected={rejected}')
    rms, k, d, rvecs, tvecs = cv2.calibrateCamera([obj] * len(fit), [v['corners'] for v in fit], size, None, None)
    for view, r, t in zip(fit, rvecs, tvecs):
        view['rms_px'], view['max_px'], view['projected'] = reprojection(obj, view['corners'], r, t, k, d)
    for view in held:
        ok, r, t = cv2.solvePnP(obj, view['corners'], k, d, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise RuntimeError('HOLDOUT_POSE_FAILED ' + view['name'])
        view['rms_px'], view['max_px'], view['projected'] = reprojection(obj, view['corners'], r, t, k, d)
    cells = set()
    for view in fit:
        cells.update(zip((view['corners'][:, 0] * 3 // size[0]).astype(int).tolist(),
                         (view['corners'][:, 1] * 3 // size[1]).astype(int).tolist()))
    for view in views:
        canvas = cv2.imread(str(view['path']))
        cv2.drawChessboardCorners(canvas, (cols, rows), view['corners'].reshape(-1, 1, 2), True)
        for p in view['projected']:
            cv2.drawMarker(canvas, (int(round(p[0])), int(round(p[1]))), (255, 255, 255), cv2.MARKER_CROSS, 6, 1)
        cv2.putText(canvas, f"{view['split']} rms={view['rms_px']:.3f}px", (8, 20), 0, 0.6, (0, 255, 255), 2)
        cv2.imwrite(str(out / 'overlay' / view['name']), canvas)
    calibration = out / 'calibration.yaml'
    fs = cv2.FileStorage(str(calibration), cv2.FILE_STORAGE_WRITE)
    fs.write('model', MODEL)
    fs.write('image_width', size[0])
    fs.write('image_height', size[1])
    fs.write('camera_matrix', k)
    fs.write('distortion', d)
    fs.write('mode', json.dumps(mode, sort_keys=True))
    fs.write('square_mm', float(square_mm))
    fs.write('inner_corners_cols', cols)
    fs.write('inner_corners_rows', rows)
    fs.write('created', time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    fs.release()
    report = {'status': 'OK', 'opencv': cv2.__version__, 'model': MODEL, 'image_size': list(size),
              'square_mm': square_mm, 'inner_corners': [cols, rows], 'fit_rms_px': float(rms),
              'holdout_rms_px': float(np.sqrt(np.mean([v['rms_px'] ** 2 for v in held]))) if held else 'NA',
              'grid_cells_covered_of_9': len(cells), 'rejected': rejected,
              'views': [{k_: v[k_] for k_ in ('name', 'sha256', 'split', 'rms_px', 'max_px')} for v in views],
              'camera_matrix': k.tolist(), 'distortion': d.ravel().tolist(),
              'calibration_sha256': sha(calibration),
              'note': 'reprojection error is not desk accuracy; verify with independent desk points'}
    save(out / 'report.json', report)
    return report


def load_calibration(path):
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not fs.isOpened() or fs.getNode('model').string() != MODEL:
        raise ValueError('INVALID_CALIBRATION_FILE')
    result = {'size': (int(fs.getNode('image_width').real()), int(fs.getNode('image_height').real())),
              'k': fs.getNode('camera_matrix').mat(), 'd': fs.getNode('distortion').mat(),
              'mode': json.loads(fs.getNode('mode').string()), 'sha256': sha(path)}
    fs.release()
    return result


def undistort(calibration, pixels):
    pts = np.asarray(pixels, np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(pts, calibration['k'], calibration['d'], P=calibration['k']).reshape(-1, 2)


def read_points(path):
    rows = []
    with path.open(newline='') as stream:
        for row in csv.DictReader(line for line in stream if not line.startswith('#')):
            rows.append({'name': row['name'], 'u': float(row['u']), 'v': float(row['v']),
                         'x_mm': float(row['x_mm']), 'y_mm': float(row['y_mm'])})
    names = [r['name'] for r in rows]
    if len(names) != len(set(names)):
        raise ValueError(f'DUPLICATE_POINT_NAME in {path}')
    return rows


def degenerate(points):
    """True when 4 or more points cannot constrain a homography (near-collinear in either space)."""
    pts = np.asarray(points, np.float64)
    if len(pts) < 4:
        return True
    hull = cv2.convexHull(pts.astype(np.float32))
    spread = np.linalg.svd(pts - pts.mean(0), compute_uv=False)
    if spread[-1] < 1e-2 * spread[0] or cv2.contourArea(hull) <= 1e-3 * spread[0] ** 2:
        return True
    if len(pts) == 4:
        for i in range(4):
            a, b, c = [pts[j] for j in range(4) if j != i]
            area = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
            if area < 1e-2 * spread[0] ** 2:
                return True
    return False


def apply_h(h, pixel):
    a, b, c = h @ np.array([pixel[0], pixel[1], 1.0])
    if abs(c) < 1e-9:
        return None
    return float(a / c), float(b / c)


def fit_desk(calibration, fit, holdout, out):
    pix = undistort(calibration, [(p['u'], p['v']) for p in fit])
    world = np.array([(p['x_mm'], p['y_mm']) for p in fit])
    if degenerate(pix) or degenerate(world):
        raise ValueError('DEGENERATE_FIT_POINTS need >=4 well spread, non-collinear points')
    if {p['name'] for p in fit} & {p['name'] for p in holdout}:
        raise ValueError('HOLDOUT_OVERLAPS_FIT')
    h, _ = cv2.findHomography(pix, world, 0)
    if h is None:
        raise ValueError('HOMOGRAPHY_FAILED')
    region = cv2.convexHull(pix.astype(np.float32)).reshape(-1, 2)
    out.mkdir(parents=True, exist_ok=False)
    desk = {'direction': 'undistorted_pixel_to_desk_mm', 'H': h.tolist(), 'units': 'mm',
            'axes': 'as defined by the fit points', 'valid_region_undistorted_px': region.tolist(),
            'region_margin_px': REGION_MARGIN_PX, 'calibration_sha256': calibration['sha256'],
            'image_size': list(calibration['size']), 'mode': calibration['mode'],
            'fit_points': len(fit)}
    save(out / 'desk.json', desk)
    results, errors = [], []
    for p in fit:
        xy = apply_h(h, undistort(calibration, [(p['u'], p['v'])])[0])
        results.append({**p, 'split': 'fit', 'error_mm': math.dist(xy, (p['x_mm'], p['y_mm']))})
    for p in holdout:
        answer = locate(calibration, desk, p['u'], p['v'], 'yes')
        row = {**p, 'split': 'holdout', **answer}
        if answer['valid']:
            row['error_mm'] = math.dist((answer['x_mm'], answer['y_mm']), (p['x_mm'], p['y_mm']))
            errors.append(row['error_mm'])
        results.append(row)
    report = {'holdout_points': len(holdout), 'holdout_valid': len(errors),
              'holdout_invalid_ratio': (len(holdout) - len(errors)) / len(holdout) if holdout else 'NA',
              'median_mm': nearest_rank(errors, .5), 'p95_mm': nearest_rank(errors, .95),
              'max_mm': max(errors) if errors else 'NA',
              'fit_max_mm': max(r['error_mm'] for r in results if r['split'] == 'fit'), 'points': results}
    save(out / 'report.json', report)
    return desk, report


def refuse(reason):
    return {'valid': False, 'reason': reason}


def locate(calibration, desk, u, v, on_plane, size=None, mode=None):
    if desk['calibration_sha256'] != calibration['sha256']:
        return refuse('CALIBRATION_CHANGED')
    if list(size or calibration['size']) != desk['image_size']:
        return refuse('IMAGE_SIZE_MISMATCH')
    if mode is not None and mode != desk['mode']:
        return refuse('CAMERA_MODE_MISMATCH')
    if on_plane != 'yes':
        return refuse('OFF_PLANE' if on_plane == 'no' else 'PLANE_CONTACT_UNKNOWN')
    w, height = desk['image_size']
    if not (math.isfinite(u) and math.isfinite(v) and 0 <= u <= w - 1 and 0 <= v <= height - 1):
        return refuse('PIXEL_OUTSIDE_IMAGE')
    pix = undistort(calibration, [(u, v)])[0]
    region = np.asarray(desk['valid_region_undistorted_px'], np.float32)
    if cv2.pointPolygonTest(region, (float(pix[0]), float(pix[1])), True) < -desk['region_margin_px']:
        return refuse('OUTSIDE_CALIBRATED_REGION')
    xy = apply_h(np.asarray(desk['H']), pix)
    if xy is None:
        return refuse('UNSTABLE_PROJECTION')
    return {'valid': True, 'x_mm': xy[0], 'y_mm': xy[1], 'reason': None}


def verify(calibration, desk, points, max_mm):
    rows = []
    for p in points:
        answer = locate(calibration, desk, p['u'], p['v'], 'yes')
        error = math.dist((answer['x_mm'], answer['y_mm']), (p['x_mm'], p['y_mm'])) if answer['valid'] else None
        rows.append({'name': p['name'], **answer, 'error_mm': error})
    bad = [r for r in rows if r['error_mm'] is None or r['error_mm'] > max_mm]
    return {'max_allowed_mm': max_mm, 'points': rows, 'status': 'VALID' if rows and not bad else 'INVALIDATE'}


def marker_pose(calibration, gray, side_mm, dictionary, marker_id):
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)))
    corners, ids, _ = detector.detectMarkers(gray)
    matches = [c for c, i in zip(corners, ([] if ids is None else ids.ravel())) if i == marker_id]
    if len(matches) != 1:
        return {'valid': False, 'reason': 'MARKER_NOT_FOUND' if not matches else 'DUPLICATE_MARKER'}
    image_points = matches[0].reshape(4, 2).astype(np.float64)
    half = side_mm / 2
    # IPPE_SQUARE order: top-left, top-right, bottom-right, bottom-left; marker x right, y up, z out.
    object_points = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
    count, rvecs, tvecs, errors = cv2.solvePnPGeneric(object_points, image_points, calibration['k'],
                                                      calibration['d'], flags=cv2.SOLVEPNP_IPPE_SQUARE)
    solutions = []
    for r, t, e in zip(rvecs, tvecs, errors.ravel()):
        solutions.append({'rvec': r.ravel().tolist(), 'tvec_mm': t.ravel().tolist(), 'reproj_rms_px': float(e),
                          'positive_depth': bool(t[2] > 0)})
    valid = [s for s in solutions if s['positive_depth']]
    if not valid:
        return {'valid': False, 'reason': 'NEGATIVE_DEPTH', 'solutions': solutions}
    valid.sort(key=lambda s: s['reproj_rms_px'])
    ratio = valid[1]['reproj_rms_px'] / max(valid[0]['reproj_rms_px'], 1e-9) if len(valid) > 1 else None
    return {'valid': True, 'frame': 'marker->camera (camera x right, y down, z forward)', 'best': valid[0],
            'ambiguity_ratio': ratio, 'ambiguous': ratio is not None and ratio < 2.0, 'solutions': solutions}


def capture(args):
    from j01_dataset import v4l2
    args.out.mkdir(parents=True, exist_ok=True)
    name = args.name or time.strftime('view-%H%M%S')
    raw = args.out / f'{name}.yuyv'
    png = args.out / f'{name}.png'
    if raw.exists() or png.exists():
        raise SystemExit('OUTPUT_EXISTS')
    time.sleep(args.delay)
    v4l2(args.device, f'--set-fmt-video=width={args.width},height={args.height},pixelformat=YUYV',
         f'--set-parm={args.fps}', '--stream-mmap=4', '--stream-skip=45', '--stream-count=1', f'--stream-to={raw}')
    data = np.fromfile(raw, np.uint8)
    if data.size != args.width * args.height * 2:
        raise RuntimeError('FRAME_SIZE_MISMATCH')
    cv2.imwrite(str(png), cv2.cvtColor(data.reshape(args.height, args.width, 2), cv2.COLOR_YUV2BGR_YUY2))
    mode = {'device': args.device, 'width': args.width, 'height': args.height, 'fourcc': 'YUYV', 'fps': args.fps,
            'mirror': False, 'rotation_deg': 0, 'crop': 'none', 'focus': 'fixed (driver exposes no focus control)'}
    mode_file = args.out / 'mode.json'
    if mode_file.exists() and json.loads(mode_file.read_text()) != mode:
        raise SystemExit('MODE_CHANGED_WITHIN_SESSION')
    save(mode_file, mode)
    print(f'saved {png} mean_luma={cv2.imread(str(png), 0).mean():.1f}')


def board(args):
    px = args.dpi / 25.4
    side = int(round(args.square_mm * px))
    cols, rows = args.cols + 1, args.rows + 1
    canvas = np.full(((rows + 2) * side, (cols + 2) * side), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                canvas[(r + 1) * side:(r + 2) * side, (c + 1) * side:(c + 2) * side] = 0
    cv2.putText(canvas, f'{args.cols}x{args.rows} inner corners, nominal {args.square_mm}mm @ {args.dpi}dpi - MEASURE',
                (side, (rows + 1) * side + side // 2), 0, side / 80, 0, 2)
    if not cv2.imwrite(str(args.out), canvas):
        raise SystemExit('WRITE_FAILED')
    print(f'{args.out}: print at 100% scale ({canvas.shape[1] / px:.0f}x{canvas.shape[0] / px:.0f} mm)')


def parse_size(text):
    w, _, h = text.partition('x')
    return int(w), int(h)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='step', required=True)
    p = sub.add_parser('capture')
    p.add_argument('--device', required=True)
    p.add_argument('--out', type=pathlib.Path, required=True)
    p.add_argument('--name')
    p.add_argument('--delay', type=float, default=3)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=360)
    p.add_argument('--fps', type=int, default=30)
    p = sub.add_parser('board')
    p.add_argument('--rows', type=int, default=6, help='inner corners')
    p.add_argument('--cols', type=int, default=9, help='inner corners')
    p.add_argument('--square-mm', type=float, default=22, help='22 mm fits A4 landscape (264x198 mm)')
    p.add_argument('--dpi', type=int, default=300)
    p.add_argument('--out', type=pathlib.Path, required=True)
    p = sub.add_parser('intrinsics')
    p.add_argument('--images', type=pathlib.Path, required=True)
    p.add_argument('--mode', type=pathlib.Path, help='mode.json from capture (default IMAGES/mode.json)')
    p.add_argument('--rows', type=int, required=True)
    p.add_argument('--cols', type=int, required=True)
    p.add_argument('--square-mm', type=float, required=True, help='measured, not nominal')
    p.add_argument('--holdout', nargs='*', default=[], help='file names never used for fitting')
    p.add_argument('--holdout-every', type=int, default=0, help='also hold out every Nth sorted image')
    p.add_argument('--out', type=pathlib.Path, required=True)
    for name in ('desk', 'locate', 'verify', 'marker'):
        p = sub.add_parser(name)
        p.add_argument('--calibration', type=pathlib.Path, required=True)
        if name == 'desk':
            p.add_argument('--fit', type=pathlib.Path, required=True)
            p.add_argument('--holdout', type=pathlib.Path, required=True)
            p.add_argument('--out', type=pathlib.Path, required=True)
        if name in ('locate', 'verify'):
            p.add_argument('--desk', type=pathlib.Path, required=True)
        if name == 'locate':
            p.add_argument('--u', type=float, required=True)
            p.add_argument('--v', type=float, required=True)
            p.add_argument('--on-plane', choices=('yes', 'no', 'unknown'), default='unknown')
            p.add_argument('--size', type=parse_size)
        if name == 'verify':
            p.add_argument('--points', type=pathlib.Path, required=True)
            p.add_argument('--max-mm', type=float, required=True)
        if name == 'marker':
            p.add_argument('--image', type=pathlib.Path, required=True)
            p.add_argument('--side-mm', type=float, required=True, help='measured marker side')
            p.add_argument('--dictionary', default='DICT_4X4_50')
            p.add_argument('--id', type=int, required=True)
    args = parser.parse_args()

    if args.step == 'capture':
        capture(args)
    elif args.step == 'board':
        board(args)
    elif args.step == 'intrinsics':
        images = sorted(p for p in args.images.iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg'))
        if not images:
            raise SystemExit('NO_IMAGES')
        mode = json.loads((args.mode or args.images / 'mode.json').read_text())
        holdout = set(args.holdout)
        if args.holdout_every:
            holdout |= {p.name for p in images[args.holdout_every - 1::args.holdout_every]}
        unknown = holdout - {p.name for p in images}
        if unknown:
            raise SystemExit(f'UNKNOWN_HOLDOUT {sorted(unknown)}')
        report = calibrate(images, args.rows, args.cols, args.square_mm, (mode['width'], mode['height']),
                           holdout, args.out, mode)
        print(json.dumps({k: v for k, v in report.items() if k != 'views'}, indent=2))
    else:
        calibration = load_calibration(args.calibration)
        if args.step == 'desk':
            _, report = fit_desk(calibration, read_points(args.fit), read_points(args.holdout), args.out)
            print(json.dumps({k: v for k, v in report.items() if k != 'points'}, indent=2))
        elif args.step == 'locate':
            desk = json.loads(args.desk.read_text())
            answer = locate(calibration, desk, args.u, args.v, args.on_plane, args.size)
            print(json.dumps(answer))
            raise SystemExit(0 if answer['valid'] else 3)
        elif args.step == 'verify':
            desk = json.loads(args.desk.read_text())
            result = verify(calibration, desk, read_points(args.points), args.max_mm)
            print(json.dumps(result, indent=2))
            raise SystemExit(0 if result['status'] == 'VALID' else 3)
        else:
            gray = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
            if gray is None or (gray.shape[1], gray.shape[0]) != calibration['size']:
                raise SystemExit('IMAGE_UNREADABLE_OR_SIZE_MISMATCH')
            result = marker_pose(calibration, gray, args.side_mm, args.dictionary, args.id)
            print(json.dumps(result, indent=2))
            raise SystemExit(0 if result['valid'] else 3)


if __name__ == '__main__':
    main()
