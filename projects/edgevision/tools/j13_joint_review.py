"""Offline Lightwheel episode review. Inspect recorded action-state alignment, never issue actions."""
import argparse
import base64
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean


def compare(action, state, radius=8):
    if len(action) != len(state) or type(radius) is not int or radius < 1 or len(action) <= 2*radius:
        raise ValueError('invalid joint series or search range')
    if any(type(n) not in (int, float) or not math.isfinite(n) for seq in (action, state) for n in seq):
        raise ValueError('invalid recorded joint values')
    anchors = range(radius, len(action)-radius)
    scores = [dict(shift=k, mae=fmean(abs(action[i]-state[i+k]) for i in anchors))
              for k in range(-radius, radius+1)]
    return dict(anchors=len(anchors), same=scores[radius]['mae'], scores=scores,
                best=min(scores, key=lambda s: (s['mae'], abs(s['shift']))))


def episode(root, prefix, dataset):
    import av
    import pyarrow.parquet as pq
    report = json.loads((root/f'{prefix}-report.json').read_bytes())
    folder = root/dataset
    if report['status'] != 'PASS' or report['dataset'] != dataset or report['episode'] != 0:
        raise ValueError('requires verified episode zero')
    info = json.loads((folder/'meta/info.json').read_bytes())
    fname = 'data/chunk-000/episode_000000.parquet'
    paths = ['videos/chunk-000/observation.images.'+cam+'/episode_000000.mp4' for cam in ('front','wrist')]
    for name in ['meta/info.json', fname, *paths]:
        if hashlib.sha256((folder/name).read_bytes()).hexdigest() != report['sha256'][name]:
            raise ValueError('source changed')
    data = pq.read_table(folder/fname).to_pydict()
    fields = ('action', 'observation.state')
    labels = info['features']['action']['names']
    if labels != info['features']['observation.state']['names'] or len(labels) != 6:
        raise ValueError('joint names differ')
    joints = []
    for i, name in enumerate(labels):
        a,s = [[row[i] for row in data[k]] for k in fields]
        joints.append(dict(name=name, a=a, s=s, stats=compare(a,s)))
    n = report['frames']
    indices = [round(i*(n-1)/48) for i in range(49)]
    views = []
    for name in paths:
        frames = []
        with av.open(str(folder/name)) as stream:
            for i, frame in enumerate(stream.decode(video=0)):
                if i in indices:
                    out = io.BytesIO()
                    frame.to_image().convert('RGB').resize((480,360)).save(out,'JPEG',quality=83)
                    frames.append(base64.b64encode(out.getvalue()).decode())
        if len(frames) != len(indices):
            raise ValueError('missing preview frames')
        views.append(frames)
    return dict(dataset=dataset, frame_count=n, task=report['task'], fps=report['fps'],
                indices=indices, joints=joints, views=views)


def build(root, out):
    items = [episode(root, 'leisaac', 'leisaac-pick-orange'), episode(root, 'so101', 'so101-place-orange')]
    if out.suffix != '.html':
        raise ValueError('HTML required')
    summary = {x['dataset']:{j['name']:j['stats'] for j in x['joints']} for x in items}
    with out.with_suffix('.json').open('x') as f:
        json.dump(summary,f,indent=2,allow_nan=False)
    for key, results in summary.items():
        print(key, results['gripper.pos']['best'], results['gripper.pos']['same'])
    csp = base64.b64encode(hashlib.sha256(JS.encode()).digest()).decode()
    with out.open('x',encoding='utf8',newline='\n') as f:
        f.write(PAGE.replace('@CSP@',csp))
        f.write('<script id="data" type="application/json">'+json.dumps(items, allow_nan=False).replace('<',r'\u003c'))
        f.write('</script><script>'+JS+'</script></body></html>')


PAGE="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:; script-src 'sha256-@CSP@'; base-uri 'none'">
<title>EdgeVisionRT · 光轮智能双视角回放</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f7f8;color:#153347;font:15px/1.6 "Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1050px;margin:auto;padding:20px}h1{font-size:26px;margin:12px 0 0}header,nav,.row{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px}
header b{color:#007564;font-size:20px}small,footer{color:#536878;font-size:13px}nav{margin:10px 0 14px;justify-content:flex-start}
button,select{font:inherit;border:1px solid #d3e2e6;background:white;color:inherit;padding:6px 12px;border-radius:7px;cursor:pointer}
button[aria-pressed=true]{background:#006b5f;color:white}section{padding:16px;background:white;border:1px solid #dbe4e9;border-radius:12px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}figure{margin:0;position:relative}img{width:100%;display:block;border-radius:8px}
figcaption{position:absolute;left:9px;top:9px;padding:2px 9px;border-radius:5px;background:#122e3ed9;color:white;font-size:13px}
input{width:100%;accent-color:#007767;margin:14px 0 5px;cursor:pointer}.mono{font:14px Consolas,monospace}
#plot{display:block;width:100%;height:164px;margin:7px 0 0;cursor:crosshair}#status{margin:12px 0 0;background:#ecf7f5;padding:12px;border-radius:6px}
.val{display:flex;gap:14px;font-weight:600}.act{color:#006e67}.obs{color:#b54f10}footer{margin:14px 2px}a{color:#006e67}
@media(max-width:550px){main{padding:11px}section{padding:9px}.pair{gap:4px}h1{font-size:21px}button,select{font-size:13px}figcaption{font-size:11px;left:4px;top:4px}#plot{height:130px}}
</style></head><body><main>
<header><b>EdgeVisionRT</b><small>J13　/　光轮智能 · LeRobot v2.1</small></header>
<h1>同一时刻，夹爪在做什么？</h1>
<small>拖动时间轴或点击曲线，对照两路相机和关节记录。每段展示 49 个采样时刻，折线使用全部记录。</small>
<nav><button>LeIsaac 抓橙子</button><button>SO-101 放橙子</button><small id="meta"></small></nav>
<section><div class="pair"><figure><img id="front" alt="正面视角"><figcaption>正面</figcaption></figure>
<figure><img id="wrist" alt="腕部视角"><figcaption>腕部</figcaption></figure></div>
<input type="range" id="seek" min="0" max="48" step="1" value="23" aria-label="采样时刻">
<div class="row"><span class="mono" id="time"></span><div class="val"><span class="act" id="a"></span><span class="obs" id="s"></span></div>
<select aria-label="关节" id="joint"></select></div><canvas id="plot"></canvas>
<div id="status"></div></section>
<footer>将第 i 帧的动作值与第 i+k 帧的状态值对照。对每个 k 使用同一段样本，首尾各去掉 8 帧，比较平均绝对误差。数值沿用数据集原始单位。最佳偏移只描述记录之间的关系，无法单独确定硬件时延或任务成功。<br>
光轮智能 LightwheelAI · <a href="https://huggingface.co/datasets/LightwheelAI/leisaac-pick-orange">LeIsaac</a> 与
<a href="https://huggingface.co/datasets/LightwheelAI/so101-place-orange">SO-101</a> 的第 0 段示范 · <a href="https://www.apache.org/licenses/LICENSE-2.0">Apache 2.0</a> · 预览已抽帧、缩小和压缩。</footer></main>"""

JS="""'use strict';
const q=id=>document.getElementById(id),ds=JSON.parse(q('data').textContent),c=q('plot'),btns=[...document.querySelectorAll('button')];
let active=0;
['肩部水平','肩部俯仰','肘部','腕部俯仰','腕部旋转','夹爪'].forEach((s,i)=>q('joint').add(new Option(s+' · '+ds[0].joints[i].name,i)));
q('joint').value='5';
function render(){
const d=ds[active],ix=Number(q('seek').value),n=d.indices[ix],j=d.joints[Number(q('joint').value)],m=j.stats;
btns.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===active)));
q('meta').textContent=d.frame_count+' 帧 · '+d.fps+' fps · '+d.task;
['front','wrist'].forEach((id,k)=>q(id).src='data:image/jpeg;base64,'+d.views[k][ix]);
q('time').textContent='F '+n+' / '+(d.frame_count-1)+'   ·   '+(n/d.fps).toFixed(2)+' s';
q('a').textContent='动作 '+j.a[n].toFixed(2);q('s').textContent='状态 '+j.s[n].toFixed(2);
q('status').textContent='比较 −8 至 +8 帧的偏移，平均绝对误差在 k = '+m.best.shift+' 时最小。原始对齐为 '+m.same.toFixed(3)+'，最佳偏移为 '+m.best.mae.toFixed(3)+'，每组对照 '+m.anchors+' 对。';
const w=c.clientWidth,h=c.clientHeight,z=window.devicePixelRatio||1;c.width=w*z;c.height=h*z;
const ctx=c.getContext('2d');ctx.scale(z,z);const lo=Math.min(...j.a,...j.s),hi=Math.max(...j.a,...j.s);
const X=i=>42+(w-51)*i/(d.frame_count-1),Y=x=>10+(h-31)*(hi-x)/(hi-lo||1);
ctx.font='11px Consolas';ctx.fillStyle='#536878';ctx.strokeStyle='#dfe9eb';
for(let i=0;i<=3;i++){let v=lo+(hi-lo)*i/3;ctx.beginPath();ctx.moveTo(42,Y(v));ctx.lineTo(w-9,Y(v));ctx.stroke();ctx.fillText(v.toFixed(1),0,Y(v)+3)}
for(let i=0;i<d.frame_count/d.fps;i+=5)ctx.fillText(i+'s',X(i*d.fps)-5,h-3);
for(let [a,color] of [[j.a,'#007b73'],[j.s,'#d26315']]){ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=1.65;a.forEach((v,i)=>i?ctx.lineTo(X(i),Y(v)):ctx.moveTo(X(i),Y(v)));ctx.stroke()}
ctx.strokeStyle='#153347';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(X(n),3);ctx.lineTo(X(n),h-16);ctx.stroke();
}
btns.forEach((b,i)=>b.onclick=()=>{active=i;render()});q('joint').onchange=render;q('seek').oninput=render;
c.onclick=e=>{q('seek').value=String(Math.round(48*(e.offsetX-42)/(c.clientWidth-51)));render()};
window.addEventListener('resize',render);render();"""

if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    build(args.root,args.out)
