"""Build a self-contained DROID development-set explorer from two completed J13 runs."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re

from j13_compare import VIEWS, load, require


def collect(last, six):
    roots = {'last': last, 'six': six}
    runs = {v: load(roots[v], v) for v in VIEWS}
    left, right = runs['last'], runs['six']
    require(left.source.keys() == right.source.keys(), 'layout ID mismatch')
    for field in ('model', 'mode', 'runner_sha256', 'binary_sha256', 'plugin_sha256'):
        require(left.run.get(field) == right.run.get(field), f'layout mismatch: {field}')

    # The two exported manifests may omit summary.json. Never guess a source revision.
    revisions = set()
    for view, root in roots.items():
        path = root / 'summary.json'
        if path.exists():
            meta = json.loads(path.read_bytes())
            require(isinstance(meta, dict) and meta.get('dataset') == 'teetone/RoboReward' and meta.get('split') == 'val'
                    and meta.get('subset') == 'DROID' and meta.get('license') == 'CC-BY-4.0'
                    and meta.get('layout') == view and meta.get('samples') == len(left.source)
                    and isinstance(meta.get('revision'), str) and re.fullmatch('[a-f0-9]{40}', meta['revision']),
                    f'{view}: unexpected dataset summary')
            revisions.add(meta['revision'])
    require(len(revisions) <= 1, 'different dataset revisions')

    records, images = [], {}
    for sid, a in left.source.items():
        b = right.source[sid]
        for field in ('group', 'video_sha256', 'row', 'file_name', 'task', 'reward',
                      'frames', 'fps', 'declared_frames'):
            require(a.get(field) == b.get(field), f'{sid}: layout mismatch: {field}')
        record = {k: a[k] for k in ('sample_id', 'group', 'video_sha256', 'task', 'reward', 'frames')}
        record['row'] = a.get('row')
        for view, run in runs.items():
            src = run.source[sid]
            key = src['image_sha256']
            jpg = roots[view] / 'blind' / (key + '.jpg')
            require(jpg.is_file(), f'{sid}: missing {view} JPEG')
            if key not in images:
                raw = jpg.read_bytes()
                require(raw.startswith(b'\xff\xd8\xff') and hashlib.sha256(raw).hexdigest() == key,
                        f'{sid}: invalid {view} JPEG')
                images[key] = base64.b64encode(raw).decode('ascii')
            record[view] = dict(image=key, indices=src['indices'], prediction=run.predictions[sid],
                                status=run.statuses[sid])
        records.append(record)
    return dict(records=records, images=images, model=left.run.get('model'), revision=next(iter(revisions), None))


def build(last, six, out):
    require(out.suffix.lower() == '.html', 'expected .html output')
    data = collect(last, six)
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    digest = base64.b64encode(hashlib.sha256(JS.encode()).digest()).decode()
    with out.open('x', encoding='utf-8', newline='\n') as f:
        f.write(PAGE.replace('@DIGEST@', digest))
        f.write('<script type="application/json" id="data">' + payload + '</script>')
        f.write('<script>' + JS + '</script></body></html>\n')
    return dict(samples=len(data['records']), distinct_images=len(data['images']), bytes=out.stat().st_size)


PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:; script-src 'sha256-@DIGEST@'; base-uri 'none'; form-action 'none'">
<title>机器人任务进度对照 · EdgeVisionRT</title>
<style>
*{box-sizing:border-box} [hidden]{display:none!important}
:root{--ink:#182937;--sub:#596c7a;--line:#dce4e8;--green:#006c5a;--tint:#e7f5f0;--paper:#f4f7f8}
body{margin:0;color:var(--ink);font:14px/1.5 "Segoe UI","Microsoft YaHei",sans-serif;background:var(--paper);font-variant-numeric:tabular-nums}
button,input,select{color:inherit;font:inherit}button,select,summary{cursor:pointer}
button{padding:0;border:0;background:transparent}button:disabled{opacity:.36;cursor:default}
button:not(:disabled):hover,select:hover{background:#edf5f4}
:focus-visible{outline:2px solid #148272;outline-offset:-2px}svg{width:18px;height:18px;vertical-align:middle;flex:none}
a{color:var(--green);text-underline-offset:3px}strong,b{font-weight:600}h1,h2,p,figure{margin:0}
.wrap{width:min(1440px,96%);padding:0 16px;margin:auto}
.flex{display:flex;gap:10px;align-items:center}.spread{justify-content:space-between}
header{background:white;border-bottom:1px solid var(--line)}header .wrap{height:54px}
.logo{font-size:18px;letter-spacing:-.6px;font-weight:700}.logo svg{color:var(--green);width:28px;height:28px}
.small,small,footer,figcaption{font-size:12px;color:var(--sub)}
#model{padding-right:14px;margin-right:4px;border-right:1px solid var(--line)}
#mode:before{content:"";background:#169578;width:7px;height:7px;border-radius:50%;display:inline-block;margin-right:7px}
.intro{padding:23px 0 21px;flex-wrap:wrap}h1{font-size:27px;letter-spacing:-.6px;font-weight:650}
#scope{color:var(--sub);margin-top:4px;font-size:13px}
.totals{gap:24px}.totals span{color:var(--sub);font-size:13px}
.totals b{font-size:23px;color:var(--ink);font-weight:600;margin:0 2px 0 5px}
.totals>div+div{border-left:1px solid #d8e0e3;padding-left:24px}
.workspace{display:grid;grid-template-columns:clamp(300px,26%,360px) minmax(0,1fr);gap:18px;align-items:start}
.panel{background:#fff;border:1px solid var(--line);border-radius:14px;overflow:hidden;min-width:0}
summary{padding:15px 17px;list-style:none;font-size:16px;font-weight:600}
summary::-webkit-details-marker{display:none}summary small{margin-left:8px;font-weight:400}
summary svg{transition:transform .15s}details[open] summary svg{transform:rotate(180deg)}
.filters{padding:0 14px 14px;display:grid;grid-template-columns:1fr 1fr;gap:9px}
input,select,.picker{border-radius:7px;min-width:0;border:1px solid #d5dfe3;background:#fff;padding:8px;font-size:13px;width:100%}
#find,.picker{grid-column:1/-1}#find{padding:8px 12px}.picker{display:flex;padding:3px;gap:2px;background:#f1f5f6;border:0}
.picker button{border-radius:5px;flex:1;padding:5px 1px;color:var(--sub)}
.picker button[aria-pressed=true]{background:white;color:var(--green);font-weight:600;box-shadow:0 1px 4px #1234401c}
.line{display:grid;grid-template-columns:minmax(0,1fr) repeat(3,34px);align-items:center;gap:4px;text-align:center;width:100%;padding:10px 14px}
.line>span:first-child{text-align:left;overflow-wrap:anywhere}
.labels{padding-block:7px;background:#f6f9fa;font-size:12px;color:var(--sub);border-block:1px solid #e7edef}
#list{max-height:clamp(295px,48vh,615px);overflow:auto;scrollbar-width:thin}
#list button+button,#relations button+button{border-top:1px solid #edf1f3}
#list small,#list strong{display:block;font-size:12px}#list strong{font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-weight:500;margin-top:2px}
#list [aria-current=true],#relations [aria-current=true]{background:var(--tint);box-shadow:inset 3px 0 var(--green)}
#list [aria-current=true] small{color:var(--green)}
.line b{width:26px;line-height:26px;border-radius:7px;margin:auto}
.ok{color:#006b50;background:#d8f0e5}.wrong{color:#915218;background:#fff1dc}
.false{background:#ffe4e4;color:#aa2935}.abstain,.error{background:#eceef4;color:#515a78}
.legend{padding:13px 16px;border-top:1px solid var(--line);font-size:12px;color:var(--sub);flex-wrap:wrap}
.reset{font-weight:600;color:var(--green);border-radius:4px;padding:3px 6px}
#case{padding:20px 22px}.nav button,.close{height:30px;width:32px;border:1px solid var(--line);border-radius:7px}
#pos{min-width:50px;text-align:center}.nav{gap:5px}
#identity{font-weight:600;color:var(--green);font-size:13px;overflow-wrap:anywhere}
.prompt{margin:15px 0 20px;align-items:flex-start;gap:24px}
#task{font:600 clamp(18px,1.6vw,23px)/1.35 "Segoe UI",sans-serif;letter-spacing:-.2px;overflow-wrap:anywhere}
.reference{border-left:1px solid var(--line);padding-left:18px;min-width:max-content;gap:9px}
.reference strong{font-size:14px;display:block}.reference b{font-size:32px;line-height:1.14}
.views{display:grid;gap:16px;grid-template-columns:1fr 1fr}figure{min-width:0}
figcaption{padding-top:8px;overflow-wrap:anywhere}.viewhead{margin-bottom:9px;font-size:15px;font-weight:600}
.viewhead svg{color:var(--sub);margin-right:5px}.grade{display:inline-flex;align-items:center;gap:8px;border-radius:7px;font-size:13px;padding:3px 10px;font-weight:500}
.grade b{font-size:17px;line-height:22px}.frame{display:block;position:relative;width:100%;aspect-ratio:2;cursor:zoom-in;overflow:hidden;border-radius:8px;background:#101619}
.frame img,dialog img{display:block;width:100%;height:100%;object-fit:contain}
.frame svg{position:absolute;right:8px;bottom:8px;color:white;background:#101820bd;border-radius:6px;width:28px;height:28px;padding:5px}
.frame:hover svg{background:var(--green)}.explain{padding-top:14px;margin-top:16px;border-top:1px solid #e6ecef;font-size:12px;color:var(--sub)}
#related{margin-top:16px}.tabbar{padding:10px 18px 0;gap:8px;flex-wrap:wrap}
.tabs{gap:16px}.tabs button{padding:6px 1px 12px;font-weight:600;color:var(--sub);border-bottom:2px solid transparent}
.tabs [aria-pressed=true]{border-color:var(--green);color:var(--green)}
#hash{font:12px/1.5 Consolas,monospace;color:var(--sub);padding-bottom:6px;overflow-wrap:anywhere}
#related .line{grid-template-columns:minmax(0,1fr) repeat(3,58px);padding-inline:18px}
#relations .line{font-size:14px;padding-block:12px}#relations small{display:inline-block;min-width:55px;margin-right:6px}
#tip{padding:10px 18px 12px;border-top:1px solid var(--line)}
#empty{text-align:center;padding:72px 16px}#empty h2{font-size:20px;margin-bottom:8px}
footer{padding:20px 0 30px;line-height:1.9}footer a{white-space:nowrap}
dialog{border:0;border-radius:14px;padding:14px;width:min(92vw,1120px);color:inherit}
dialog::backdrop{background:#0a182ace}dialog img{max-height:73vh;margin:12px 0;border-radius:6px;background:#101619}
#imginfo{overflow-wrap:anywhere}#count{font-size:13px}#revision{overflow-wrap:anywhere}
@media(max-width:1040px){
.wrap{width:100%;padding:0 14px}.workspace{grid-template-columns:270px minmax(0,1fr);gap:12px}
#case{padding:16px}.views{gap:10px}.viewhead{font-size:14px}.viewhead svg{display:none}.grade{padding:3px 6px}
.line{grid-template-columns:minmax(0,1fr) repeat(3,30px);padding-inline:10px}.filters{padding-inline:10px}
#related .line{grid-template-columns:minmax(0,1fr) repeat(3,42px)}.totals{gap:14px}.totals>div+div{padding-left:14px}}
@media(max-width:850px){
.workspace{grid-template-columns:1fr}.intro{padding:14px 2px;gap:9px}.totals b{font-size:17px}
h1{font-size:23px}summary{padding:12px 15px}#list{max-height:32vh}.filters{grid-template-columns:1fr 1fr}
#drawer{scroll-margin:10px}.prompt{margin:12px 0 16px}.viewhead svg{display:inline-block}#case{padding:15px}}
@media(max-width:570px){
.wrap{padding:0 10px}header .wrap{height:46px}.logo{font-size:16px}#model{display:none}
#scope{font-size:12px}.totals{flex-wrap:wrap;gap:12px}.totals span{font-size:12px}.totals>div+div{padding-left:12px}
.views{grid-template-columns:1fr;gap:17px}.prompt{flex-direction:column;gap:10px}
.reference{border:0;padding:0;display:flex;align-items:center}.reference div{display:flex;gap:8px;align-items:center}
.reference b{font-size:20px}.reference small{font-size:14px}#case{padding:12px}.nav button{width:27px}
#identity{font-size:12px}.nav{gap:3px}.viewhead{margin-bottom:6px}figcaption{padding-top:4px}
#related .line{grid-template-columns:minmax(0,1fr) repeat(3,28px);padding-inline:11px}
#relations .line{font-size:13px}#relations small{display:block}.tabbar{padding-inline:12px}
.tabs{gap:12px}.tabs button{font-size:13px}#tip{padding-inline:12px}select,input,#find{font-size:16px}
}
</style></head>
<body>
<svg aria-hidden="true" style="display:none" xmlns="http://www.w3.org/2000/svg">
<symbol id="arrow" viewBox="0 0 24 24"><path d="m9 6 6 6-6 6" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" fill="none"/></symbol>
<symbol id="expand" viewBox="0 0 24 24"><path d="M15 4h5v5m-5 11h5v-5M9 4H4v5m5 11H4v-5" stroke="currentColor" stroke-width="2" fill="none" stroke-linecap="round"/></symbol>
</svg>
<header><div class="wrap flex spread"><div class="logo flex">
<svg viewBox="0 0 28 28" fill="none" aria-hidden="true"><rect width="28" height="28" rx="8" fill="currentColor"/>
<path d="M10 6H6v4m12-4h4v4M10 22H6v-4m12 4h4v-4" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
<circle cx="14" cy="14" r="4" fill="#fff"/></svg>EdgeVisionRT</div>
<div class="flex small"><span id="model"></span><span id="mode">离线审阅</span></div></div></header>
<main class="wrap">
<section class="intro flex spread">
<div><h1>机器人任务进度对照</h1><p id="scope"></p></div>
<div class="totals flex" aria-label="全部样例统计"><span>全部样例答对数</span>
<div><span>终帧</span><b id="lastHits"></b><span id="lastTotal"></span></div>
<div><span>六帧</span><b id="sixHits"></b><span id="sixTotal"></span></div></div>
</section>
<div class="workspace">
<details class="panel" id="drawer" open>
<summary class="flex spread"><span>选择样例<small id="count" aria-live="polite"></small></span><svg viewBox="0 0 24 24" aria-hidden="true"><path d="m6 9 6 6 6-6" stroke="currentColor" stroke-width="2" fill="none"/></svg></summary>
<div class="filters">
<input id="find" type="search" aria-label="搜索指令或编号" placeholder="搜索英文指令、轨迹号或行号">
<select aria-label="源轨迹" id="group"><option value="">全部源轨迹</option></select>
<select aria-label="判断结果" id="result"><option value="">全部结果</option><option value="ok">答对</option>
<option value="wrong">答错</option><option value="false">误报完成</option><option value="abstain">模型拒答</option><option value="error">运行错误</option></select>
<div id="views" class="picker" role="group" aria-label="在哪种输入中匹配结果"><button data-view="any">任一输入</button><button data-view="last">仅看终帧</button><button data-view="six">仅看六帧</button></div>
</div>
<div class="line labels" id="listHead"><span>轨迹与任务</span><span>参考</span><span>终帧</span><span>六帧</span></div>
<div id="list"></div>
<div class="legend flex spread"><span>— 拒答　! 运行错误</span><button class="reset">重置筛选</button></div>
</details>
<div>
<section id="empty" class="panel" hidden><h2>没有符合条件的样例</h2><button class="reset">清除筛选，查看全部样例</button></section>
<section id="case" class="panel">
<div class="flex spread"><div id="identity"></div><div class="nav flex">
<button id="prev" aria-label="上一条" title="上一条（左方向键）"><svg style="transform:rotate(180deg)" aria-hidden="true"><use href="#arrow"/></svg></button>
<span class="small" id="pos"></span>
<button id="next" aria-label="下一条" title="下一条（右方向键）"><svg aria-hidden="true"><use href="#arrow"/></svg></button></div></div>
<div class="flex spread prompt"><h2 id="task" lang="en" aria-live="polite"></h2>
<div class="reference flex"><b id="reward"></b><div><small>参考等级</small><strong id="level"></strong></div></div></div>
<div class="views">
<figure>
<div class="flex spread viewhead"><span><svg viewBox="0 0 20 20" fill="none" aria-hidden="true">
<rect x="1.5" y="3.5" width="17" height="13" rx="2" stroke="currentColor" stroke-width="1.5"/>
<path d="m2 14 5-5 4 4 2-2 5 4" stroke="currentColor" stroke-width="1.5"/><circle cx="13.5" cy="7.5" r="1.5" fill="currentColor"/></svg>终帧</span><span id="lastGrade"></span></div>
<button id="lastZoom" class="frame" aria-label="放大终帧输入"><img id="lastImage" alt="模型输入的最后一帧"><svg aria-hidden="true"><use href="#expand"/></svg></button>
<figcaption id="lastInfo"></figcaption>
</figure>
<figure>
<div class="flex spread viewhead"><span><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M1 4h5v5H1zm6.5 0h5v5h-5zM14 4h5v5h-5zM1 11h5v5H1zm6.5 0h5v5h-5zm6.5 0h5v5h-5z" fill="currentColor"/></svg>六帧拼图</span><span id="sixGrade"></span></div>
<button id="sixZoom" class="frame" aria-label="放大六帧输入"><img id="sixImage" alt="模型输入的六帧拼图"><svg aria-hidden="true"><use href="#expand"/></svg></button>
<figcaption id="sixInfo"></figcaption>
</figure>
</div>
<div class="explain">参考等级　1 未成功　·　2 略有进展　·　3 部分完成　·　4 接近完成　·　5 完全完成</div>
</section>
<section class="panel" id="related">
<div class="flex spread tabbar">
<div class="flex tabs"><button id="sameVideo"></button><button id="sameGroup"></button></div>
<span id="hash"></span></div>
<div class="line labels"><span>验证集行号与原始指令</span><span>参考</span><span>终帧</span><span>六帧</span></div>
<div id="relations"></div><p class="small" id="tip"></p>
</section>
</div></div>
<footer>
<p>等级完全一致计为答对。参考低于 5 而模型给 5 计为误报完成。总数包含模型拒答和运行错误。帧号和行号从 0 开始。</p>
<p>本页用于开发集分析。不同指令和截短片段可能来自同一次操作，不能据此估计实机成功率。图像为模型实际输入，经过抽帧、缩放、填边或拼图，未嵌入原视频。</p>
<p>数据来源　<a id="source" href="https://huggingface.co/datasets/teetone/RoboReward" target="_blank" rel="noopener noreferrer">Lee 等 · RoboReward</a>
<span id="revision"></span>　/　<a href="https://droid-dataset.github.io/" target="_blank" rel="noopener noreferrer">DROID</a>　/　
<a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener noreferrer">CC BY 4.0</a>　<span id="modelNote"></span></p>
</footer></main>
<dialog id="zoom" aria-labelledby="imgtitle"><div class="flex spread"><strong id="imgtitle"></strong>
<button class="close" aria-label="关闭大图" id="close">✕</button></div><img id="large" alt="放大的模型输入图">
<div id="imginfo" class="small"></div></dialog>"""


JS = """'use strict';
const $ = id => document.getElementById(id);
const data = JSON.parse($('data').textContent), rows = data.records;
const narrow = matchMedia('(max-width:850px)');
const views = ['last','six'], levels = ['','未成功','略有进展','部分完成','接近完成','完全完成'];
const labels = {last:'终帧',six:'六帧拼图'};
const reasons = {ok:'答对',wrong:'答错',false:'误报完成',abstain:'模型拒答',error:'运行错误'};
const distinct = (set,key) => new Set(set.map(r => r[key])).size;
function add(parent,tag,text,css=''){
  const el=document.createElement(tag);
  el.className=css; el.textContent=text; parent.append(el); return el;
}
function classify(r,v){
  const {prediction:p,status}=r[v];
  if(status==='ERROR') return 'error';
  if(status==='ABSTAIN') return 'abstain';
  if(p===r.reward) return 'ok';
  return p===5?'false':'wrong';
}
function groupBy(field){
  const groups=new Map();
  for(const r of rows){
    if(!groups.has(r[field])) groups.set(r[field],[]);
    groups.get(r[field]).push(r);
  }
  return groups;
}
const order=(a,b)=>a.group.localeCompare(b.group,'en',{numeric:true})||
  (a.row??0)-(b.row??0)||a.sample_id.localeCompare(b.sample_id);
rows.sort(order);
const groups=groupBy('group'), videos=groupBy('video_sha256');
// Prefer one shared video with different tasks spanning a wide range of reference levels.
const variety=g=>100*distinct(g,'reward')+10*(Math.max(...g.map(r=>r.reward))-Math.min(...g.map(r=>r.reward)))+distinct(g,'task');
const alternatives=[...videos.values()].filter(g=>distinct(g,'task')>1);
alternatives.sort((a,b)=>variety(b)-variety(a));
const initial=alternatives[0]?.[0]??rows[0];
let active=initial, selected=[], view='any', related='video';
$('scope').textContent='RoboReward 验证集 · DROID　'+groups.size+' 条源轨迹 · '+videos.size+' 个视频 · '+rows.length+' 条样例';
$('model').textContent=data.model||'Jetson';
$('modelNote').textContent='模型 '+(data.model||'未记录');
if(data.revision){
  $('source').href+='/tree/'+data.revision+'/val';
  $('revision').textContent=' · '+data.revision.slice(0,8);
  $('revision').title=data.revision;
}
for(const v of views){
  $(v+'Hits').textContent=rows.filter(r=>classify(r,v)==='ok').length;
  $(v+'Total').textContent='/ '+rows.length;
}
for(const [id,items] of groups) $('group').add(new Option(id+' · '+items.length+' 条',id));
function matches(r){
  const query=$('find').value.trim().toLowerCase();
  const state=$('result').value;
  if($('group').value && r.group!==$('group').value) return false;
  if(query && ![r.task,r.group,String(r.row??''),r.sample_id,r.video_sha256].some(x=>x.toLowerCase().includes(query))) return false;
  return !state || (view==='any'?views:[view]).some(v=>{
    const kind=classify(r,v);
    return kind===state || (state==='wrong' && kind==='false');
  });
}
function row(parent,r,compact){
  const b=add(parent,'button','','line');
  b.title=r.task;
  b.setAttribute('aria-current',String(r===active));
  const text=add(b,'span',''), id=r.row==null?r.sample_id.slice(0,8):'#'+r.row;
  add(text,'small',compact?r.group+' · '+id:id);
  add(text,compact?'strong':'span',r.task).lang='en';
  add(b,'b',r.reward);
  for(const v of views){
    const k=classify(r,v);
    const badge=add(b,'b',k==='abstain'?'—':k==='error'?'!':r[v].prediction,k);
    badge.title=labels[v]+' · '+reasons[k];
  }
  b.onclick=()=>{
    if(!selected.includes(r)) reset(r);
    else choose(r);
    if(narrow.matches){
      $('drawer').open=false;
      $('case').scrollIntoView({block:'nearest'});
    }
  };
}
function showRelated(){
  const video=videos.get(active.video_sha256), group=groups.get(active.group), same=related==='video';
  $('sameVideo').textContent='同一视频 · '+video.length;
  $('sameGroup').textContent='同源轨迹 · '+group.length;
  $('sameVideo').setAttribute('aria-pressed',String(same));
  $('sameGroup').setAttribute('aria-pressed',String(!same));
  $('hash').textContent=same?'SHA-256 '+active.video_sha256.slice(0,12)+'…':'DROID '+active.group;
  $('hash').title=same?active.video_sha256:'';
  $('relations').replaceChildren();
  const peers=same?video:group;
  for(const r of peers) row($('relations'),r,false);
  let note=same?(video.length===1?'此视频只有这一条指令。':'视频字节完全相同，可对照不同指令下的评分。'):
    '同一条源轨迹可能包含改写指令和不同长度的片段。';
  if(peers.some(r=>!selected.includes(r))) note+='选择筛选范围外的行会重置筛选。';
  $('tip').textContent=note;
}
function showImage(v){
  const r=active, p=r[v], k=classify(r,v);
  const grade=$(v+'Grade');
  grade.className='grade '+k; grade.replaceChildren();
  if(k==='error'||k==='abstain') add(grade,'span',reasons[k]);
  else{
    const delta=p.prediction-r.reward;
    add(grade,'b',p.prediction);
    add(grade,'span',k==='wrong'?(delta>0?'高估 ':'低估 ')+Math.abs(delta)+' 级':reasons[k]);
  }
  $(v+'Image').src='data:image/jpeg;base64,'+data.images[p.image];
  $(v+'Info').textContent=v==='last'?'最后可见帧 #'+p.indices[0]+'　·　共 '+r.frames+' 帧':
    '按行从左至右　'+p.indices.join('  ·  ');
}
function choose(r){
  active=r;
  const i=selected.indexOf(r);
  const list=$('list');
  [...list.children].forEach((b,j)=>b.setAttribute('aria-current',String(i===j)));
  $('empty').hidden=!!r; $('case').hidden=!r; $('related').hidden=!r;
  if(!r) return;
  const bounds=list.getBoundingClientRect(), el=list.children[i].getBoundingClientRect();
  if(el.top<bounds.top) list.scrollTop+=el.top-bounds.top;
  if(el.bottom>bounds.bottom) list.scrollTop+=el.bottom-bounds.bottom;
  $('prev').disabled=i===0; $('next').disabled=i===selected.length-1;
  $('pos').textContent=(i+1)+' / '+selected.length;
  $('identity').textContent='源轨迹 '+r.group+'　·　'+(r.row==null?r.sample_id:'验证集 #'+r.row);
  $('identity').title='ID '+r.sample_id;
  $('task').textContent=r.task;
  $('reward').textContent=r.reward; $('level').textContent=levels[r.reward];
  views.forEach(showImage);
  showRelated();
}
function filter(){
  selected=rows.filter(matches);
  $('count').textContent=selected.length+' / '+rows.length;
  for(const b of $('views').children) b.setAttribute('aria-pressed',String(b.dataset.view===view));
  $('list').replaceChildren();
  for(const r of selected) row($('list'),r,true);
  choose(selected.includes(active)?active:selected[0]);
}
function reset(r){
  for(const id of ['find','group','result']) $(id).value='';
  view='any'; active=r; filter();
}
function move(step){
  const r=selected[selected.indexOf(active)+step];
  if(r) choose(r);
}
for(const b of $('views').children) b.onclick=()=>{view=b.dataset.view;filter()};
for(const b of document.querySelectorAll('.reset')) b.onclick=()=>{related='video';reset(initial)};
$('find').oninput=filter; $('group').onchange=filter; $('result').onchange=filter;
$('sameVideo').onclick=()=>{related='video';showRelated()};
$('sameGroup').onclick=()=>{related='group';showRelated()};
$('prev').onclick=()=>move(-1); $('next').onclick=()=>move(1);
document.addEventListener('keydown',e=>{
  if($('zoom').open || ['INPUT','SELECT'].includes(e.target.tagName) || e.altKey || e.ctrlKey || e.metaKey) return;
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
    e.preventDefault(); move(e.key==='ArrowLeft'?-1:1);
  }
});
for(const v of views) $(v+'Zoom').onclick=()=>{
  $('large').src=$(v+'Image').src;
  $('imgtitle').textContent=labels[v]+'　·　'+active.task;
  $('imginfo').textContent='输入图 SHA-256　'+active[v].image;
  $('zoom').showModal();
};
$('close').onclick=()=>$('zoom').close();
$('zoom').onclick=e=>{if(e.target===$('zoom')) $('zoom').close()};
function resize(){
  $('drawer').open=!narrow.matches;
  if(active) choose(active);
}
narrow.addEventListener('change',resize);
if(window.ResizeObserver){
  new ResizeObserver(()=>{$('listHead').style.width=$('list').clientWidth+'px'}).observe($('list'));
}
$('drawer').ontoggle=()=>{if($('drawer').open&&active) choose(active)};
filter(); resize();
"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('last', 'six', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(build(args.last, args.six, args.out)))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
