"""Metric optical-axis depth from registered uint16 RGB-D, never monocular RGB.

prepare --archive FILE --out NEW_DIR extracts the pinned TUM desk or Redwood sample.
run --root DIR [--out NEW.json] replays it with a separate sorted-pixel check.
Scale means raw units per metre. ROI is half-open (x0,y0,x1,y1) in depth pixels.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tarfile
import time
import zipfile

import numpy as np


TUM = 'https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz'
REDWOOD = 'https://github.com/isl-org/open3d_downloads/releases/download/20220301-data/SampleRedwoodRGBDImages.zip'
TUM_SHA = 'e983d6830916e66dc4a46a71368046b149b283de87769690e7aa4e0b9483530c'
REDWOOD_SHA = '4f161ba04d81cbe628fc69dac20552749f1b255b0090fe51c766e5d02355937b'
COUNT = 30
TUM_PAIRS = 'b6527b2f286f8dfdbb1e19d66e1294ba1922b7e8868211d83a5923f5170ec9d4'
REDWOOD_PAIRS = '35b970831259addf5bf6370b100e37ea63696a62052884968cb8884f40ba6361'


class Depth:
    """Use one instance per stream. Reject invalid pixels before computing quantiles."""
    def __init__(self):
        self.last = -1

    def step(self, depth_uint16, frame_id, *, scale=1000.0, roi=None):
        if type(frame_id) is not int or frame_id < 0:
            raise ValueError('invalid frame ID')
        result = dict(frame_id=frame_id, valid=False, depth_m=None, near_m=None,
                      valid_ratio=0., valid_count=0, pixel_count=0, roi=None)
        if frame_id <= self.last:
            return dict(result, reason='STALE_FRAME')
        self.last = frame_id
        depth = depth_uint16
        if not (isinstance(depth, np.ndarray) and depth.ndim == 2 and depth.dtype == np.uint16 and depth.size):
            return dict(result, reason='BAD_DEPTH')
        if type(scale) not in (int, float) or not 1 <= scale <= 65535:
            return dict(result, reason='BAD_SCALE')
        h, w = depth.shape
        if roi is None:
            rw, rh = max(1, w//4), max(1, h//4)
            x, y = (w-rw)//2, (h-rh)//2
            roi = (x, y, x+rw, y+rh)
        if not (isinstance(roi, (list, tuple)) and len(roi) == 4 and all(type(v) is int for v in roi)
                and 0 <= roi[0] < roi[2] <= w and 0 <= roi[1] < roi[3] <= h):
            return dict(result, reason='BAD_ROI')
        x, y, u, v = roi
        region = depth[y:v, x:u]
        valid = region[(region > 0) & (region < 65535)]
        n = int(valid.size)
        result.update(roi=list(roi), valid_count=n, pixel_count=int(region.size), valid_ratio=n/region.size)
        if not n:
            return dict(result, reason='NO_DEPTH')
        if 2*n < region.size:
            return dict(result, reason='LOW_COVERAGE')
        # Nearest-rank foreground P10 and conventional median. Cast before adding uint16.
        near, lo, hi = (n-1)//10, (n-1)//2, n//2
        valid.partition((near, lo, hi))
        return dict(result, valid=True, reason='OK', near_m=int(valid[near])/scale,
                    depth_m=(int(valid[lo])+int(valid[hi]))/(2*scale))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def associate(depth, color):
    """TUM one-to-one greedy nearest timestamps, strict <20 ms, inputs in us."""
    pairs, used_d, used_c = [], set(), set()
    for _, d, c in sorted((abs(d-c), d, c) for d in depth for c in color if abs(d-c) < 20000):
        if d not in used_d and c not in used_c:
            pairs.append((d, c))
            used_d.add(d)
            used_c.add(c)
    return sorted(pairs)


def prepare(archive, out):
    checksum = digest(archive)
    if checksum not in (TUM_SHA, REDWOOD_SHA):
        raise ValueError('unexpected archive SHA-256')
    out.mkdir(parents=True, exist_ok=False)
    for name in ('color', 'depth'):
        (out/name).mkdir()
    if checksum == REDWOOD_SHA:
        with zipfile.ZipFile(archive) as z:
            files = [f'{kind}/{i:05d}.{ext}' for i in range(5)
                     for kind, ext in [('color', 'jpg'), ('depth', 'png')]]
            for name in files+['rgbd.match', 'camera_primesense.json']:
                (out/name).write_bytes(z.read(name))
        return
    folder = 'rgbd_dataset_freiburg1_desk/'
    with tarfile.open(archive, 'r:gz') as tar:
        def stamps(kind):
            lines = tar.extractfile(folder+kind+'.txt').read().decode().splitlines()
            return {int(t.replace('.', '')): p for t, p in
                    (line.split() for line in lines if line and not line.startswith('#'))}
        depths, colors = stamps('depth'), stamps('rgb')
        pairs = associate(depths, colors)[:COUNT]
        if len(pairs) != COUNT:
            raise ValueError('insufficient RGB-D associations')
        wanted = {folder+source: f'{kind}/{i:05d}.png' for i, (d, c) in enumerate(pairs)
                  for source, kind in [(depths[d], 'depth'), (colors[c], 'color')]}
        # Read members in archive order to avoid repeated gzip seeks.
        for entry in sorted((tar.getmember(k) for k in wanted), key=lambda t: t.offset):
            (out/wanted[entry.name]).write_bytes(tar.extractfile(entry).read())
    (out/'pairs_us.json').write_bytes((json.dumps(pairs)+'\n').encode())


def verify(depth, row, scale):
    """Independent sort on Python integers, separate from the timed path."""
    x, y, u, v = row['roi']
    values = sorted(n for n in depth[y:v, x:u].ravel().tolist() if 0 < n < 65535)
    n = len(values)
    expected = n*2 >= (u-x)*(v-y)
    if row['valid_count'] != n or row['valid'] != expected:
        raise ValueError('invalid coverage')
    if expected:
        median = (values[(n-1)//2]+values[n//2])/(2*scale)
        if row['depth_m'] != median or row['near_m'] != values[math.ceil(n/10)-1]/scale:
            raise ValueError('depth mismatch')


def run(root, roi=None):
    import cv2

    tum = (root/'pairs_us.json').is_file()
    if tum:
        pairs = json.loads((root/'pairs_us.json').read_bytes())
        if len(pairs) != COUNT or pairs != [list(x) for x in associate(*zip(*pairs))]:
            raise ValueError('invalid timestamps')
        scale, count, ext = 5000, COUNT, 'png'
    else:
        scale, count, ext = 1000, 5, 'jpg'
        lines = (root/'rgbd.match').read_text().splitlines()
        if lines != [f'depth/{i:05d}.png color/{i:05d}.jpg' for i in range(5)]:
            raise ValueError('invalid Redwood manifest')
    measurements, times, checksums = [], [], {}
    estimator = Depth()
    for i in range(count):
        color, dep = f'color/{i:05d}.{ext}', f'depth/{i:05d}.png'
        rgb = cv2.imread(str(root/color), cv2.IMREAD_COLOR)
        depth = cv2.imread(str(root/dep), cv2.IMREAD_UNCHANGED)
        if (rgb is None or depth is None or rgb.shape != (480, 640, 3)
                or depth.shape != (480, 640) or depth.dtype != np.uint16):
            raise ValueError(f'bad RGB-D pair {i}')
        checksums[color], checksums[dep] = digest(root/color), digest(root/dep)
        start = time.perf_counter_ns()
        row = estimator.step(depth, i, scale=scale, roi=roi)
        times.append((time.perf_counter_ns()-start)/1e6)
        if row['roi'] is None:
            raise ValueError(row['reason'])
        verify(depth, row, scale)
        if tum:
            row.update(depth_us=pairs[i][0], color_us=pairs[i][1], skew_us=abs(pairs[i][0]-pairs[i][1]))
        measurements.append(row)
    manifest = 'pairs_us.json' if tum else 'rgbd.match'
    checksums[manifest] = digest(root/manifest)
    binding = hashlib.sha256(json.dumps(checksums, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if binding != (TUM_PAIRS if tum else REDWOOD_PAIRS):
        raise ValueError('RGB-D sample digest mismatch')
    times.sort()
    return dict(source=TUM if tum else REDWOOD, archive_sha256=TUM_SHA if tum else REDWOOD_SHA,
                scale_units_per_m=scale, sample_sha256=binding, width=640, height=480, frames=count,
                checked=len(measurements),
                valid=sum(row['valid'] for row in measurements), measurements=measurements, files=checksums,
                step_ms=dict(p50=times[(count-1)//2], p95=times[math.ceil(.95*count)-1]),
                note='Registered per source documentation. ROI median and nearest-rank P10 of optical-axis '
                     'depth. Sorted pixel checks verify arithmetic, not physical accuracy. Timing excludes IO.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='mode', required=True)
    extract = commands.add_parser('prepare')
    extract.add_argument('--archive', type=Path, required=True)
    extract.add_argument('--out', type=Path, required=True)
    replay = commands.add_parser('run')
    replay.add_argument('--root', type=Path, required=True)
    replay.add_argument('--roi', type=int, nargs=4)
    replay.add_argument('--out', type=Path)
    args = cli.parse_args()
    if args.mode == 'prepare':
        prepare(args.archive, args.out)
    else:
        report = run(args.root, args.roi)
        if args.out:
            with args.out.open('x', encoding='utf8') as stream:
                stream.write(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print(json.dumps({k: v for k, v in report.items() if k not in ('measurements', 'files')}))
