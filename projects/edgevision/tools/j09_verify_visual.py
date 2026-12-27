"""Recompute visual pilot and confirmation metrics, plus each VDD_IN integral."""
import hashlib
import json
from pathlib import Path

import j09_object_score
from j09_power import integrate
from j09_verify_agreement import verify as agreement

BASE = Path(__file__).resolve().parents[1]/'evidence/2026-12-28/vision'


def check(ok, where):
    if not ok:
        raise ValueError(where)


def verify():
    agreement(BASE/'agree')
    for split, folder in [('pilot','primary'), ('confirm','val9'), ('full','agree')]:
        if split != 'full':
            result = j09_object_score.verify(BASE/folder)
            entries = result['predictions_sha256']
            key = 'predictions_sha256'
        else:
            result = json.loads((BASE/folder/'summary.json').read_bytes())
            entries = {k:result['tracks_sha256'][k] for k in result['runs']}
            key = 'tracks_sha256'
        for arm, digest in entries.items():
            name = split+'-'+arm
            d = json.loads((BASE/(name+'.json')).read_bytes())
            raw = (BASE/(name+'-rail.json')).read_bytes()
            power = json.loads(raw)
            j = integrate(power['samples_ns_mv_ma'],power['window_ns'],None)['joules']
            check(d[key]==digest and d['engine_sha256']==result['engine_sha256'],name)
            check(hashlib.sha256(raw).hexdigest()==d['power_sha256'] and abs(j-d['joules'])<.00001,name)
            check(sum(d['sources'].values())==d['frames']==sum(d['counts'].values()),name)
            if split != 'full':
                total = result['runs'][arm]['total']
                check(d['sources']==total['sources'] and d['frames']==total['frames'],name)
                hits = total['same_class']['hits50']
            else:
                hits = result['runs'][arm]['onset_cup_bottle']['matched']
            print(name, d['frames'], d['sources']['yolo'], round(j,2), hits)


if __name__ == '__main__':
    verify()
