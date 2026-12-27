"""Compare aligned reference and dequantized floating tensors for one bound J01 input."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np


META = {'__sample_id__', '__input_sha256__', '__kind__'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


@contextmanager
def archive(path, kind):
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
        stream.seek(0)
        z = np.load(stream, allow_pickle=False)
        require(isinstance(z, np.lib.npyio.NpzFile), f'{kind}: expected NPZ')
        with z:
            keys = set(z.files)
            require(len(keys) == len(z.files) and META <= keys, f'{kind}: duplicate or missing fields')
            names = keys - META
            require(names and all(k and k == k.strip() and not k.endswith('.npy') for k in names),
                    f'{kind}: expected named tensors')
            meta = {}
            for k in META:
                x = z[k]
                require(isinstance(x, np.ndarray) and x.shape == () and x.dtype.kind == 'U',
                        f'{kind}: expected scalar string {k}')
                meta[k] = x.item()
            require(meta['__kind__'] == kind, f'expected kind {kind}')
            sid, sha = meta['__sample_id__'], meta['__input_sha256__']
            require(sid and sid == sid.strip() and re.fullmatch('[0-9a-f]{64}', sha), f'{kind}: bad sample')
            yield z, names, (sid, sha), digest.hexdigest()


def scaled(x):
    """Return a direction and log10 L2 norm without squaring the original magnitude."""
    scale = np.max(np.abs(x))
    if scale == 0:
        return None, None
    unit = x / scale
    norm = np.sqrt(np.sum(unit * unit))
    return unit / norm, float(np.log10(scale) + np.log10(norm))


def metrics(name, reference, candidate):
    for x in (reference, candidate):
        require(isinstance(x, np.ndarray) and x.dtype.kind == 'f' and x.itemsize in (2, 4, 8),
                f'{name}: expected floating tensors')
        require(x.size and np.isfinite(x).all(), f'{name}: empty or nonfinite tensor')
    require(reference.shape == candidate.shape, f'{name}: shape mismatch')
    a, b = reference.astype(np.float64), candidate.astype(np.float64)
    with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
        error = np.abs(a - b)
        peak = float(np.max(error))
        mae = float(np.mean(error / peak) * peak) if peak else 0.0
        p99 = float(np.percentile(error, 99))
        u, log_signal = scaled(a)
        v, _ = scaled(b)
        cosine = sqnr = cosine_reason = sqnr_reason = None
        if u is None:
            cosine_reason = sqnr_reason = 'ZERO_REFERENCE'
        else:
            if v is None:
                cosine_reason = 'ZERO_CANDIDATE'
            else:
                cosine = float(np.clip(np.sum(u * v), -1, 1))
            if peak:
                _, log_noise = scaled(error)
                sqnr = 20 * (log_signal - log_noise)
            else:
                sqnr_reason = 'EXACT_MATCH'
    return dict(shape=list(a.shape), elements=int(a.size), reference_dtype=str(reference.dtype),
                candidate_dtype=str(candidate.dtype), mae=mae, p99_abs_error=p99, max_abs_error=peak,
                cosine=cosine, cosine_reason=cosine_reason, sqnr_db=sqnr, sqnr_reason=sqnr_reason)


def compare(reference, candidate):
    with archive(reference, 'reference') as ref, archive(candidate, 'dequantized') as dq:
        require(ref[2] == dq[2], 'sample ID or input SHA-256 mismatch')
        require(ref[1] == dq[1], f'tensor names differ: {sorted(ref[1] ^ dq[1])}')
        tensors = {k: metrics(k, ref[0][k], dq[0][k]) for k in sorted(ref[1])}
        return dict(sample_id=ref[2][0], input_sha256=ref[2][1], reference_sha256=ref[3],
                    candidate_sha256=dq[3], candidate_kind='dequantized', tensors=tensors)


def run(reference, candidate, out):
    result = compare(reference, candidate)
    payload = json.dumps(result, indent=2, allow_nan=False)
    with out.open('x', encoding='utf8') as f:
        f.write(payload + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('reference', 'candidate', 'out'):
        parser.add_argument('--' + key, required=True, type=Path)
    args = parser.parse_args()
    try:
        report = run(args.reference, args.candidate, args.out)
        print(json.dumps({'sample_id': report['sample_id'], 'tensors': len(report['tensors'])}))
    except (OSError, ValueError, BadZipFile, EOFError, FloatingPointError) as exc:
        parser.error(str(exc))
