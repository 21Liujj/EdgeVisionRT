"""Paired on-board CPU ablation with fixed TensorRT and independently checked predictions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import threading
import time

from j09_power import integrate, rails
from j09_task_replay import sample_rail
from j09_visual import CLOCK, distribution
from j13_flow import check, digest

FIELDS = ['clip','id','read','pre','infer','decode','service']
ORDER = ('U','P','D','F','F','D','P','U')


def measure(files, prep, infer, decode, warm=False):
    import cv2
    precision, trace = [], []
    for clip, path in enumerate(files):
        cap = cv2.VideoCapture(str(path))
        try:
            check(cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-10)<.01,'fps')
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            for i in range(n):
                t0 = CLOCK()
                ok, bgr = cap.read()
                check(ok and bgr.shape == (180,320,3),'frame')
                t1 = CLOCK()
                x, geom = prep(bgr)
                t2 = CLOCK()
                raw = infer(x)
                t3 = CLOCK()
                ds = decode(raw,geom)
                t4 = CLOCK()
                trace.append([clip,i,t1-t0,t2-t1,t3-t2,t4-t3,t4-t0])
                precision.append((clip,i,ds))
                if warm and len(trace)==5:
                    return
            check(n>=5 and not cap.read()[0],'count')
        finally:
            cap.release()
    return precision, trace


def stats(rows):
    return {k:distribution([r[i]/1e6 for r in rows]) for i,k in enumerate(FIELDS) if i>=2}


def benchmark(a):
    import cv2
    import numpy as np
    import j09_candidates
    import j09_pack
    import yolo_reference as base
    from j01_ptq_eval import predict

    def original(frame):
        chw,geom = base.letterbox(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        return chw[None].astype(np.float32)/np.float32(255),geom

    files = sorted(a.clips.glob('*.mp4'))
    check(files and all(digest(p)==p.stem for p in files),'input hashes')
    cv2.setNumThreads(1)
    pack, select = j09_pack.load(a.lib), j09_candidates.load(a.lib)
    a.out.mkdir(parents=True,exist_ok=False)
    meta = dict(inputs=[p.stem for p in files], engine_sha256=digest(a.engine), lib_sha256=digest(a.lib),
                code_sha256=digest(Path(__file__)), opencv=cv2.__version__, numpy=np.__version__, rounds=[])
    ref = None
    with predict(a.engine) as infer, ThreadPoolExecutor(max_workers=1) as pool:
        for idx, mode in enumerate(ORDER):
            prep = pack if mode in 'PF' else original
            decoder = select if mode in 'DF' else base.decode
            measure(files,prep,infer,decoder,True)
            stop = threading.Event()
            monitor = pool.submit(sample_rail,rails(Path('/sys/class/hwmon')),stop)
            try:
                time.sleep(.16)
                start = CLOCK()
                ds, trace = measure(files,prep,infer,decoder)
                end = CLOCK()
                time.sleep(.16)
            finally:
                stop.set()
            power = integrate([[t-start,mv,ma] for t,mv,ma in monitor.result()], end-start,None)
            pwr = a.out/f'{idx}-rail.json'
            pwr.write_bytes(json.dumps(power).encode())
            sha = hashlib.sha256(json.dumps(ds,separators=(',',':'),allow_nan=False).encode()).hexdigest()
            if ref is None:
                ref = sha
            check(sha == ref, 'candidate differs from reference')
            name = a.out/f'{idx}.csv'
            with name.open('x',encoding='utf8',newline='') as f:
                writer = csv.writer(f,lineterminator='\n')
                writer.writerow(FIELDS)
                writer.writerows(trace)
            row = dict(mode=mode,n=len(trace), stages_ms=stats(trace), seconds=(end-start)/1e9,
                       joules=power['joules'], power_sha256=digest(pwr), timing_sha256=digest(name),
                       detections_sha256=sha)
            meta['rounds'].append(row)
            print(idx,mode,round(row['joules'],3),round(row['stages_ms']['service']['p95'],4),sha[:8],flush=True)
    (a.out/'summary.json').write_bytes(json.dumps(meta,indent=2).encode())


def verify(root):
    meta = json.loads((root/'summary.json').read_bytes())
    check([r['mode'] for r in meta['rounds']]==list(ORDER),'order')
    check(len({r['detections_sha256'] for r in meta['rounds']})==1,'predictions')
    keys = None
    for idx,r in enumerate(meta['rounds']):
        p, t = root/f'{idx}-rail.json', root/f'{idx}.csv'
        check(digest(p)==r['power_sha256'] and digest(t)==r['timing_sha256'],'trace hashes')
        d = json.loads(p.read_bytes())
        j = integrate(d['samples_ns_mv_ma'], d['window_ns'],None)['joules']
        with t.open(encoding='utf8',newline='') as f:
            reader = csv.reader(f)
            check(next(reader)==FIELDS,'columns')
            rows = [list(map(int,x)) for x in reader]
        curr = [(row[0],row[1]) for row in rows]
        if keys is None:
            keys = curr
        check(curr==keys and len(set(curr))==len(rows)==r['n'],'frame keys')
        check(all(min(z)>=0 and sum(z[2:6])==z[6] for z in rows),'duration')
        check(abs(j-r['joules'])<1e-5 and d['window_ns']/1e9==r['seconds'],'rail integral')
        measured = stats(rows)
        check(measured.keys()==r['stages_ms'].keys(), 'stage set')
        for stage, metrics in measured.items():
            reported = r['stages_ms'][stage]
            # Python versions differ in float summation. Keep rank statistics exact.
            check(metrics.keys()==reported.keys() and all(
                (abs(reported[k]-v)<1e-10 if k=='mean' else reported[k]==v)
                for k,v in metrics.items()), 'statistics')
        print(idx,r['mode'],len(rows),round(j,3),*(round(r['stages_ms'][k]['p95'],3)
              for k in ('pre','infer','decode','service')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('engine','lib','clips','out','verify'):
        parser.add_argument('--'+name,type=Path)
    args=parser.parse_args()
    if args.verify:
        verify(args.verify)
    else:
        check(all((args.clips,args.engine,args.out,args.lib)),'missing arguments')
        benchmark(args)
