"""Paired analyses for the frozen extension, including an exploratory prompt comparison."""
import argparse
from pathlib import Path
import json
import hashlib
from statistics import mean
import j13_compare as scores
import j13_vlm as pilot
from j13_resident import RUBRIC
from j13_compare import require


def check_run(folder, layout, goal=False):
    run = scores.load(folder,layout)
    reqs = (folder/'jetson/requests.jsonl').read_bytes()
    require(hashlib.sha256(reqs).hexdigest()==run.run['request_stream_sha256'],'request stream changed')
    requests = reqs.splitlines(keepends=True)
    audit = [json.loads(x) for x in (folder/'jetson/audit.jsonl').read_bytes().splitlines()]
    controls = json.loads((folder/'jetson/controls.json').read_bytes())
    require(len(requests)==len(audit)+2 and len(controls)==2 and all(x['match'] is True for x in controls),
            'controls failed')
    for item, wire in zip(audit+[x['audit'] for x in controls], requests):
        require(hashlib.sha256(wire).hexdigest()==item['request_sha256'],'wire hash')
        request = json.loads(wire)
        source = run.source[item['sample_id']]
        messages = request['messages']
        require(request['request_id']==item['request_id'] and len(messages)==2 and
                messages[0]['text']==(RUBRIC if goal else pilot.SYSTEM) and
                messages[1]['text']==pilot.VIEWS[layout]+' Task: '+json.dumps(source['task'],ensure_ascii=False)
                and len(messages[1]['image_paths'])==1
                and Path(messages[1]['image_paths'][0]).name==source['image_sha256']+'.jpg',
                'request does not match the selected condition')
    return run


def summarize(rows, views):
    require(rows,'empty stratum')
    common = [r for r in rows if all(r[v]!='UNKNOWN' for v in views)]
    def stats(entries, view):
        s = scores.score(entries,view)
        keep = ('answered','coverage','correct','answered_mae','false_fives','predicted_fives','runtime_errors')
        return dict(**{k:s[k] for k in keep},threes=sum(r[view]==3 for r in entries),
                    true_fives=sum(r[view]==r['reward']==5 for r in entries),
                    reference_fives=sum(r['reward']==5 for r in entries))
    ref = views+['constant3']
    return dict(total=len(rows), groups=len(set(r['group'] for r in rows)), shared=len(common),
                all={v:stats(rows,v) for v in ref},paired={v:stats(common,v) for v in ref},
                equal_group_mae={v:scores.equal_group(common,v)['answered_mae'] if common else 'NA' for v in ref})


def analyze(root):
    last = check_run(root/'last-d28','last')
    six = check_run(root/'six-d28','six')
    goal = check_run(root/'six-goal','six',True)
    require(six.source == goal.source and last.source.keys()==six.source.keys(),'unpaired samples')
    for field in ('model','binary_sha256','plugin_sha256','parser_sha256','prompt_code_sha256'):
        require(last.run[field]==six.run[field]==goal.run[field], 'different inference bundle')
    rows = []
    for sid, s in six.source.items():
        require(all(s[k]==last.source[sid][k] for k in ('reward','group','task','video_sha256','frames',
                                                         'penultimate_gap','declared_frames')), 'source drift')
        r = dict(s, constant3=3, constant3_status='RATED')
        for name, data in (('last',last),('six',six),('goal',goal)):
            r[name] = data.predictions[sid]
            r[name+'_status'] = data.statuses[sid]
        rows.append(r)
    return dict(extension=summarize(rows,['last','six']),
                no_gap=summarize([r for r in rows if not r['penultimate_gap']],['last','six']),
                exact_counts=summarize([r for r in rows if r['frames']==r['declared_frames']],['last','six']),
                exploratory=summarize(rows,['six','goal']))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    a=cli.parse_args()
    report=analyze(a.root)
    with a.out.open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
