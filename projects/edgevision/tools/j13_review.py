"""Generate a local, self-contained review of the pinned nine-sample development pilot."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
from j13_ratings import evaluate
from j13_roboreward import PILOT, sha, require, samples, VERSION

LAYOUTS = ('last', 'six', 'repeat')


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def media(path, expected):
    raw = path.read_bytes()
    require(sha(raw) == expected, 'media changed')
    return base64.b64encode(raw).decode()


def collect(root):
    records = samples((root/'rr-val.jsonl').read_bytes(), PILOT)
    views, movies, metrics = {}, {}, []
    by_id = {r['sample_id']: r for r in records}
    for r in records:
        r.update(ratings=[], images=[])
    for layout in LAYOUTS:
        p = root/(layout+'-v2')
        meta = json.loads((p/'summary.json').read_bytes())
        require(meta['layout'] == layout and meta['revision'] == VERSION, 'wrong input revision')
        run = json.loads((p/'jetson/run.json').read_bytes())
        require(sha((p/'blind/inputs.jsonl').read_bytes()) == run['inputs_sha256'], 'unbound results')
        predictions = lines(p/'jetson/predictions.jsonl')
        pred = {x['sample_id']: x['prediction'] for x in predictions}
        stats = evaluate([dict(sample_id=x['sample_id'],reward=x['reward']) for x in records], predictions)
        metrics.append([stats['answered'], stats['correct'], stats['answered_mae']])
        sources = lines(p/'source.jsonl')
        inputs = lines(p/'blind/inputs.jsonl')
        audit = lines(p/'jetson/audit.jsonl')
        require(len(sources) == len(inputs) == len(audit) == len(records), 'partial run')
        require([row['sample_id'] for row in sources] == list(by_id), 'wrong rows')
        for s, b, a in zip(sources, inputs, audit):
            sid, v, key = s['sample_id'], s['video_sha256'], s['image_sha256']
            r = by_id[sid]
            require(sid == b['sample_id'] == a['sample_id'] and r['task'] == b['task']
                    and s['row'] == r['row'] and key == b['image_sha256'] == a['image']
                    and a['status'] == ('ABSTAIN' if pred[sid]=='UNKNOWN' else 'RATED'), 'bad binding')
            if key not in views:
                views[key] = media(p/'blind'/(key+'.jpg'), key)
            if v not in movies:
                movies[v] = media(root/('rr%05d.mp4'%r['row']), v)
            require(r.get('video', v) == v, 'different movie across layouts')
            r.update(video=v, frames=s['frames'], fps=s['fps'])
            r['images'].append(key)
            r['ratings'].append(pred[sid])
    records.sort(key=lambda r: (r['group']!='42218', r['row']))
    return dict(records=records, views=views, movies=movies, metrics=metrics)


def build(root, output):
    require(output.suffix.lower()=='.html', 'expected html')
    payload = json.dumps(collect(root), ensure_ascii=True, allow_nan=False).replace('<', r'\u003c')
    csp = base64.b64encode(hashlib.sha256(JS.encode()).digest()).decode()
    with output.open('x', encoding='utf8', newline='\n') as f:
        f.write(PAGE.replace('@CSP@', csp))
        f.write('<script id="raw" type="application/json">'+payload+'</script><script>'+JS+'</script></body></html>')


PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:; media-src data:; script-src 'sha256-@CSP@'; base-uri 'none'">
<title>EdgeVisionRT · 机器人任务进度对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f7f8;color:#153347;font:15px/1.6 "Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1190px;padding:26px 24px 40px;margin:auto}.brand{display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;color:#007767}
.brand b{font-size:20px;letter-spacing:-.6px}small,footer{color:#536878;font-size:13px}h1{font-size:29px;margin:20px 0 2px;letter-spacing:-.5px}h2{font-size:17px;margin:0 0 10px}
p{margin:4px 0 14px}.main{display:grid;grid-template-columns:1.3fr 1fr;gap:16px}.panel{min-width:0;background:white;padding:18px;border:1px solid #dbe4e9;border-radius:12px}
.fig{display:grid;place-items:center;background:#102330;aspect-ratio:2/1;border-radius:8px;overflow:hidden}
video,img{width:100%;height:100%;max-height:100%;object-fit:contain;min-height:0}.fig>*{grid-area:1/1;max-width:100%;width:100%;height:100%;position:absolute;inset:0}.fig{position:relative}
button{font:inherit;background:white;color:inherit;border:0;cursor:pointer}button:hover{background:#e6f3ee}button[aria-pressed=true]{background:#006b5f;color:white}
#tabs{display:flex;gap:3px;flex-wrap:wrap;margin-bottom:12px}#tabs button{font-size:13px;padding:6px 10px;border-radius:6px}
#task{font-weight:600;font-size:18px;margin:8px 0 5px;line-height:1.4}#desc{margin-top:12px;color:#557080;font-size:13px}
#nums{display:grid;grid-template-columns:repeat(4,1fr);margin-top:15px;border-top:1px solid #dee8ed;padding-top:12px}
#nums b{display:block;font:600 23px/1.35 Consolas,monospace}.cols{display:grid;grid-template-columns:2.6fr repeat(4,1fr);text-align:center;gap:2px;align-items:center}
.cols>:first-child{text-align:left}.head{background:#f5f8f9;color:#607583;font-size:12px;border-radius:5px;padding:7px 8px}
#cases button{padding:9px 8px;width:100%;border-bottom:1px solid #e5eeee;font:14px/1.42 "Segoe UI","Microsoft YaHei",sans-serif;border-radius:4px}
#cases span+span{font-family:Consolas,monospace}#cases button:focus-visible{outline:3px solid #ed960e}.pass{color:#087662;font-weight:bold}button[aria-pressed=true] .pass{color:#cbffcc}
#cases+small{display:block;margin-top:10px}.results{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:18px 0}
.results article{background:white;border:1px solid #dbe4e9;border-radius:10px;padding:12px 16px}.results strong{display:block;margin-top:4px;font-size:17px}
.note{border-left:4px solid #008272;padding:8px 14px;background:#e6f3f1;border-radius:0 8px 8px 0;margin:18px 0}
footer{line-height:1.9}a{color:#006e67}b,strong{font-weight:600}
@media(max-width:900px){.main{grid-template-columns:1fr}.results{gap:7px}.results article{padding:11px}.results strong{font-size:14px}}
@media(max-width:610px){main{padding:15px 10px}h1{font-size:23px}.results{grid-template-columns:1fr}.results article{display:flex;align-items:center;justify-content:space-between;gap:8px}.results strong{margin:0}.panel{padding:12px}#tabs button{padding:6px 7px}.head,#cases button{font-size:12px;padding-left:4px;padding-right:4px}#task{font-size:16px}}
</style></head><body><main>
<div class="brand"><b>EdgeVisionRT</b><small>J13　/　Jetson Orin Nano　·　Qwen3-VL-2B</small></div>
<h1>机器人完成了多少？</h1>
<p>RoboReward 验证集 · DROID 子集。4 条源轨迹，7 份不同视频，9 条指令与视频配对。分数从 1 到 5，5 表示完整完成。</p>
<div id="stats" class="results"></div>
<div class="main"><section class="panel"><div id="tabs"></div>
<div class="fig"><video controls playsinline muted preload="metadata"></video><img hidden alt="模型实际接收的任务画面"></div>
<div id="desc"></div><div id="task"></div><small id="group"></small><div id="nums"></div></section>
<section class="panel"><h2>选择试次对照</h2>
<div class="cols head"><span>任务</span><span>参考</span><span>终帧</span><span>六帧</span><span>重复</span></div>
<div id="cases"></div><small>前三行使用同一视频，短片 A、B、C 来自这条轨迹。横线表示模型拒答。点击任一行切换试次。</small></section></div>
<div class="note"><b>先比较前三行，再看同一指令的短片。</b> 模型能分清目标容器吗？杯子已经离开夹爪了吗？重复组将同一终帧放入六格，使用与六帧组相同的提示词，用于观察布局和重复图像对回答的影响。</div>
<footer>每组的命中数以全部 9 条为分母，平均绝对误差只统计有评分的样例。样本为开发集定向选择，未做独立测试。原片播放时长按容器显示，帧数使用解码得到的实际画面数。<br>
来源为 <a href="https://huggingface.co/datasets/teetone/RoboReward">teetone / RoboReward</a>（<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>）中的 <a href="https://droid-dataset.github.io/">DROID</a>。保留原指令，新增中文短名、缩放、填边与拼图。仅供离线审阅。</footer></main>"""

JS = """'use strict';
const data=JSON.parse(document.getElementById('raw').textContent),q=id=>document.getElementById(id);
const v=document.querySelector('video'),img=document.querySelector('img');
const titles=['蓝杯入银碗','移动电缆','蓝杯入小罐','短片 A','短片 B','短片 C','杯子离盘','蓝杯上盘','瓶子堆叠'];
const labels=['终帧','六帧','重复终帧'],tabs=['原片','终帧','六帧拼图','重复终帧'];
let cur=0,view=0;
function add(p,t,s,cls=''){const e=document.createElement(t);e.textContent=s;e.className=cls;p.appendChild(e);return e}
function score(x){return x==='UNKNOWN'?'—':String(x)}
function update(){
const r=data.records[cur];v.pause();v.hidden=view!==0;img.hidden=!view;
if(view===0){if(v.dataset.key!==r.video){v.src='data:video/mp4;base64,'+data.movies[r.video];v.dataset.key=r.video}v.currentTime=0}
else img.src='data:image/jpeg;base64,'+data.views[r.images[view-1]];
q('desc').textContent=['原始验证视频','最后一张可显示画面','按时间从左到右，从上到下排列','六格均为同一张终帧'][view]+'　·　'+r.frames+' 帧 / '+r.fps+' fps';
q('task').textContent=r.task;q('group').textContent='DROID 源轨迹 '+r.group+'　·　验证集行号 '+r.row+'（从 0 计）';
q('nums').replaceChildren();[r.reward,...r.ratings].forEach((x,i)=>{let col=add(q('nums'),'div','');add(col,'small',['参考',...labels][i]);add(col,'b',score(x),i&&x===r.reward?'pass':'')});
[...q('cases').children].forEach((b,i)=>b.setAttribute('aria-pressed',String(cur===i)));
[...q('tabs').children].forEach((b,i)=>b.setAttribute('aria-pressed',String(view===i)));
}
data.metrics.forEach(([n,ok,err],i)=>{let a=add(q('stats'),'article','');add(a,'b',labels[i]);add(a,'strong','命中 '+ok+'/9');add(a,'small','回答 '+n+' 条 · 误差 '+(n?err.toFixed(2):'—'))});
tabs.forEach((t,i)=>{add(q('tabs'),'button',t).onclick=()=>{view=i;update()}});
data.records.forEach((r,i)=>{let b=add(q('cases'),'button','','cols');add(b,'span',titles[i]);add(b,'span',r.reward);r.ratings.forEach(x=>add(b,'span',score(x),x===r.reward?'pass':''));b.onclick=()=>{cur=i;update()}});
update();"""


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    build(args.root, args.out)
