#!/usr/bin/env python3
"""Build a portable J14 replay from one 30 fps J05 clip and its evidence files."""
import argparse
import base64
import hashlib
import json
import math
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        for n, line in enumerate(f, 1):
            row = json.loads(line)
            require(isinstance(row, dict), f'{path.name}:{n} expected an object')
            yield row


def pick(row, keys):
    return {k: row[k] for k in keys.split() if k in row}


def box(item):
    b = item['box']
    require(isinstance(b, list) and len(b) == 4 and
            all(type(x) in (int, float) and math.isfinite(x) for x in b)
            and b[2] > b[0] and b[3] > b[1], 'invalid image box')
    return b


def collect(run):
    def report(*paths):
        for name in paths:
            path = run / name
            if path.is_file():
                obj = json.loads(path.read_text(encoding='utf-8-sig'))
                require(isinstance(obj, dict), f'{name} must be a JSON object')
                return obj
        return {}

    frames, events, seen = {}, [], {}
    stream, last = None, 0
    for f in rows(run / 'vision/tracks.jsonl'):
        key = f['session'], f['generation'], f['size']
        if stream is None:
            stream = key
            require(len(f['size']) == 2 and all(type(n) is int and n > 0 for n in f['size']), 'bad size')
        require(stream == key, 'use one session, generation and image size per video')
        i = f['frame_id']
        require(type(i) is int and i > last, 'duplicate or out-of-order frame')
        require(type(f['t_ns']) is int and abs(f['t_ns'] - (i - 1) * 1e9 / 30) <= 1000,
                f'frame {i} does not match 30 fps video time')
        frames[i] = dict(objects=[[o['track_id'], box(o), o['identity'] == 'known'
                                   and o['confirmed'] and not o['conflicted']]
                                  for o in f['tracks'] if o['visible']],
                         hands=[[h['hand_id'], box(h)] for h in f['hands']])
        last = i
    require(stream is not None, 'no frames')
    for e in rows(run / 'vision/events.jsonl'):
        geom, eid, i = e['geometry'], e['event_id'], e['frame_id']
        require(geom in ('box', 'mask') and (geom, eid) not in seen, 'bad or duplicate event')
        seen[geom, eid] = e
        require(eid.rsplit('/', 5)[:2] == [stream[0], str(stream[1])] and type(i) is int and i in frames and
                abs(e['t_s'] - (i - 1) / 30) <= 1e-6, f'unmatched event: {eid}')
        events.append(pick(e, 'event_id geometry kind frame_id hand_id track_id reason'))
    events.sort(key=lambda e: e['frame_id'])
    task = report('task/decision.json')
    require(task.get('status') and task.get('reason'), 'missing task decision or reason')
    clearance = report('clearance.json', 'task/clearance.json', 'vision/clearance.json')
    evidence = task.get('evidence') or {}
    obs = clearance.get('observations', evidence.get('observations', []))
    for o in obs:
        place = seen.get((o['geometry'], o['place_event_id']))
        require(place and place['kind'] == 'PLACE' and o.get('place_frame', place['frame_id']) == place['frame_id']
                and o.get('place_hand_id', place['hand_id']) == place['hand_id'], 'clearance PLACE mismatch')
        if 'first_frame' in o:
            require(o['first_frame'] in frames and o['last_frame'] in frames and
                    place['frame_id'] < o['first_frame'] <= o['last_frame'], 'bad clearance window')
    device = report('device/report.json')
    serial = pick(device, 'mode status trace time_requests time_accepted time_rejected time_timeouts')
    if device:
        serial['rtt'] = pick(device.get('host_roundtrip', {}), 'n p50_us p95_us p99_us')
        serial['sessions'] = [pick(s, 'generation session_id hello_to_ack_ms accepted_pairs valid_samples imu_samples')
                              for s in device.get('sessions', device.get('handshakes', []))]
    return dict(session=stream[0], generation=stream[1], size=stream[2], frames=frames, last=last,
                events=events, task=pick(task, 'status reason'), missing=evidence.get('missing', []),
                observations=[pick(o, 'geometry place_event_id place_frame place_hand_id status reason '
                                      'first_frame last_frame samples reliable_ids') for o in obs],
                serial=serial, ground=pick(report('ground/result.json'), 'selection reason elapsed_ms'),
                ros=pick(report('ros-verify.json'), 'storage counts total'))


def industrial_report(path):
    report = json.loads(path.read_text(encoding='utf-8'))
    require(report.get('mode') == 'COMPOSED_FIXTURES' and report.get('status') == 'FIXTURES_PASS'
            and all(report.get(k) is False for k in ('physical_bus', 'command_sent', 'synchronized_sources')),
            'expected an independent synthetic workcell report')
    scenarios = report.get('scenarios')
    checks = report.get('wire_checks')
    require(isinstance(scenarios, list) and isinstance(checks, list)
            and type(report.get('passed')) is int and type(report.get('checked')) is int
            and len(scenarios) == report['passed'] > 0 and len(checks) == report['checked'] > 0
            and all(row.get('status') and row['status'] == row.get('expected') for row in scenarios)
            and all(type(row.get('accepted')) is bool for row in checks), 'invalid workcell results')
    return dict(checked=len(checks), accepted=sum(row['accepted'] for row in checks),
                scenarios=[pick(row, 'vision can rtu status') for row in scenarios])


def build(run, video, out, force=False, workcell=None):
    require(out.suffix.lower() in ('.html', '.htm'), 'output must be an HTML file')
    require(video.resolve() != out.resolve(), 'video and output must differ')
    data = collect(run)
    if workcell:
        data['industrial'] = industrial_report(workcell)
    # JSON remains inert inside a raw-text script even if a session contains </script>.
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    digest = base64.b64encode(hashlib.sha256(SCRIPT.encode()).digest()).decode()
    with video.open('rb') as source:
        require(source.read(12)[4:8] == b'ftyp', 'expected an MP4 file')
        source.seek(0)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open('w' if force else 'x', encoding='utf-8', newline='\n') as page:
            before, after = HTML.replace('@HASH@', digest).split('@VIDEO@')
            page.write(before)
            while chunk := source.read(3 * 1024 * 1024):
                page.write(base64.b64encode(chunk).decode())
            page.write(after)
            page.write('<script id="data" type="application/json">' + payload + '</script>')
            page.write('<script>' + SCRIPT + '</script></body></html>')
    return dict(out=str(out), bytes=out.stat().st_size, frames=len(data['frames']), events=len(data['events']),
                task=data['task']['status'])


HTML = r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src data:; style-src 'unsafe-inline'; script-src 'sha256-@HASH@'; base-uri 'none'; form-action 'none'">
<title>EdgeVisionRT · 离线回放</title>
<style>
:root{--ink:#14242d;--muted:#5d707b;--line:#dce4e8;--accent:#007b71;--soft:#e7f6f3;--mono:'SFMono-Regular',Consolas,monospace}
*{box-sizing:border-box}body{margin:0;background:#f4f7f8;color:var(--ink);font:14px/1.55 system-ui,'Microsoft YaHei',sans-serif}
button,input,select{font:inherit;accent-color:var(--accent)}button,select{cursor:pointer;color:inherit;border:0;background:none}
button{padding:0}button:hover,summary:hover{color:var(--accent)}button:focus-visible,input:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #23aca2;outline-offset:1px}
svg{width:19px;height:19px;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round;vertical-align:middle}
.wrap{width:min(1240px,94%);margin:auto}.row{display:flex;align-items:center;gap:12px}.spacer{flex:1}
header{background:white;border-bottom:1px solid var(--line)}header .row{height:64px}
.brand{font:750 21px system-ui;letter-spacing:-.75px}.brand span{color:var(--accent)}
.logo{height:32px;width:32px;color:var(--accent);stroke-width:2.3}
.divider{height:17px;border-left:1px solid #ccd6db;margin:0 4px}
small,.muted{color:var(--muted);font-size:13px}code,.mono,time{font:13px var(--mono);font-variant-numeric:tabular-nums}
#session{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:45vw}
h1,h2,p{margin:0}h1{font-size:20px;line-height:1.35}h2{font-size:16px}
.card{background:white;border:1px solid var(--line);border-radius:14px;overflow:hidden;box-shadow:0 2px 4px #1b3b4205}
.verdict{padding:17px 3px;gap:16px}.signal{color:#a06007;background:#fff0ce;display:grid;place-items:center;width:42px;height:42px;border-radius:50%;flex:none}
.signal svg{width:24px;height:24px}.signal.ok{background:var(--soft);color:var(--accent)}#tag{font:bold 11px var(--mono);letter-spacing:.5px;color:#665636;background:#ebe8de;border-radius:5px;padding:4px 7px}
#reason{margin-top:5px;color:#52636c}.grid{display:grid;grid-template-columns:minmax(0,2.25fr) minmax(318px,1fr);gap:18px}
.bar{min-height:52px;padding:0 18px;gap:14px}.bar label{cursor:pointer;font-size:13px;display:flex;align-items:center;gap:5px;white-space:nowrap}
input[type=checkbox]{margin:0;width:15px;height:15px}#showHands{accent-color:#b77708}
#stage{position:relative;background:#10212a;cursor:pointer}video,canvas{display:block;width:100%;height:100%;position:absolute;inset:0}
canvas{pointer-events:none}#warning{padding:18px;color:#fff;background:#892f19eb;position:absolute;inset:0;display:grid;place-content:center;text-align:center}
[hidden]{display:none!important}#player:fullscreen{display:flex;flex-direction:column;justify-content:center;background:#0f181d;color:white}
#player:fullscreen #stage{width:min(100vw,calc((100vh - 136px) * var(--ratio)));margin:0 auto}#player:fullscreen .muted{color:#c6d3d8}
.controls{padding:10px 18px 13px}.controls .row{gap:12px}.rail{height:25px;position:relative;display:flex;align-items:center}
#seek{width:100%;margin:0;cursor:pointer;z-index:1;height:12px}.tick{background:#109084;width:3px;height:6px;position:absolute;top:0;border-radius:4px}
#play{background:var(--accent);color:white;border-radius:50%;width:35px;height:35px;display:grid;place-items:center}
#play svg{fill:currentColor;stroke:none;width:18px}#play:hover{background:#005e57}.icon{line-height:1;height:34px;min-width:22px}
#speed{border-radius:6px;padding:4px;background:#eef3f4;color:var(--ink);font-size:13px}
aside{position:relative}.timeline{position:absolute;inset:0;display:flex;flex-direction:column}
.segments{display:flex;background:#eff3f5;border-radius:7px;padding:3px}.segments button{font-size:12px;border-radius:5px;padding:4px 11px}
.segments [aria-pressed=true]{color:var(--accent);background:white;box-shadow:0 1px 3px #233e4725;font-weight:bold}
#events{overflow:auto;flex:1;min-height:0;border-top:1px solid var(--line);padding:6px 8px}
.event{width:100%;display:flex;text-align:left;align-items:center;gap:13px;border-radius:8px;padding:11px 12px;position:relative}
.event:hover{background:#f2f7f8}.event[aria-current=true]{color:var(--accent);background:var(--soft)}
.event time{font-weight:600;min-width:64px}.dot{position:relative;width:9px;height:9px;border-radius:50%;border:2px solid currentColor;color:#79919d;flex:none}
.event[aria-current=true] .dot{background:var(--accent);color:var(--accent)}.event.warn .dot{color:#c68126}
.event strong{font-weight:620}.event small{display:block;font-size:12px;overflow-wrap:anywhere}.event svg{width:15px;color:#8599a0}
.note{border-top:1px solid var(--line);font-size:12px;color:var(--muted);padding:12px 18px}
#evidence{margin:18px 0;padding:18px 21px}#evidence>div+div{margin-top:14px;padding-top:12px;border-top:1px solid var(--line)}
#evidence code{overflow-wrap:anywhere;font-size:12px}#evidence p{margin-top:6px}#evidence button{color:var(--accent);font-weight:600;margin-right:18px;padding:6px 0}
details{margin-bottom:14px}summary{cursor:pointer;padding:15px 20px;font-weight:600;list-style-position:inside}
summary small{margin-left:12px;font-weight:400}details>div{padding:0 20px 18px;overflow-x:auto}
details p+p{margin-top:8px}table{border-collapse:collapse;width:100%;font:13px var(--mono);white-space:nowrap;margin:12px 0}
th,td{text-align:left;border-bottom:1px solid var(--line);padding:10px}th{background:#f2f6f7;font:13px system-ui}
footer{padding:8px 0 28px;color:var(--muted);font-size:12px}.mono{white-space:nowrap}
@media(max-width:920px){.grid{grid-template-columns:1fr}aside .timeline{position:static}#events{max-height:340px}.event{padding:9px}.bar{min-height:48px}}
@media(max-width:600px){header .row{height:54px;gap:7px}.wrap{width:94%}.logo{width:26px}.brand{font-size:18px}
#session,.wide,.signal{display:none}.verdict{padding:14px 4px}h1{font-size:18px}#reason{font-size:13px}.bar{padding:0 12px;gap:10px}
.controls{padding:6px 10px 10px}.controls .row{gap:7px}.controls .mono{font-size:11px}.icon{min-width:19px}
#play{height:31px;width:31px}.grid{gap:12px}#evidence{margin:12px 0;padding:14px}summary small{display:block;margin:6px 0 0}
h2{font-size:15px}#evidence .row{align-items:flex-start;flex-direction:column;gap:4px}.event{gap:10px}}
</style></head><body>
<header><div class="wrap row">
<svg class="logo" viewBox="0 0 28 28"><path d="M3 10V4h7m8 0h7v6m0 8v6h-7m-8 0H3v-6"/><circle cx="14" cy="14" r="5"/></svg>
<div class="brand">EdgeVision<span>RT</span></div><i class="divider"></i><span class="muted">离线回放</span>
<div class="spacer"></div><code class="muted" id="session"></code></div></header>
<main class="wrap"><section class="verdict row">
<div class="signal" id="signal"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 11v6m0-11v1"/></svg></div>
<div><div class="row"><h1 id="status"></h1><span id="tag"></span></div><p id="reason"></p></div></section>
<div class="grid"><section id="player" class="card">
<div class="row bar"><h2>视频回放</h2><code class="muted" id="frame"></code><span class="spacer"></span>
<label><input type="checkbox" id="showObjects" checked>目标框</label><label><input type="checkbox" id="showHands">手框</label></div>
<div id="stage"><video id="video" muted playsinline preload="auto" src="data:video/mp4;base64,@VIDEO@"></video><canvas id="overlay"></canvas><div id="warning" hidden></div></div>
<div class="controls"><div class="rail" id="rail"><input id="seek" type="range" min="1" max="1" value="1" step="1" aria-label="逐帧定位"></div>
<div class="row"><button class="icon" id="prev" title="上一帧（←）" aria-label="上一帧"><svg viewBox="0 0 24 24"><path d="M6 5v14m12-14L9 12l9 7z"/></svg></button>
<button id="play" title="播放或暂停（空格）" aria-label="播放或暂停"><svg viewBox="0 0 20 20"><path id="symbol" d="M5 3l12 7-12 7Z"/></svg></button>
<button class="icon" id="next" title="下一帧（→）" aria-label="下一帧"><svg viewBox="0 0 24 24"><path d="M18 5v14M6 5l9 7-9 7z"/></svg></button>
<span class="mono" id="clock"></span><span class="spacer"></span>
<select id="speed" aria-label="播放速度"><option value=".25">0.25×</option><option value=".5">0.5×</option><option value="1" selected>1×</option><option value="1.5">1.5×</option><option value="2">2×</option></select>
<button class="icon" id="full" aria-label="全屏" title="全屏"><svg viewBox="0 0 24 24"><path d="M4 10V4h6m4 0h6v6m0 4v6h-6m-4 0H4v-6"/></svg></button>
</div></div></section>
<aside class="card"><div class="timeline"><div class="bar row"><h2>事件时间线</h2><span id="count" class="muted"></span><span class="spacer"></span>
<div class="segments"><button id="box" aria-pressed="true">框距离</button><button id="mask" aria-pressed="false">掩膜距离</button></div></div>
<div id="events"></div><div class="note">点击事件暂停并定位。两种几何方法独立显示，事件数不相加。</div></div></aside></div>
<section class="card" id="evidence"></section>
<details class="card" id="industrial" hidden><summary>工业总线验证<small id="busLabel"></small></summary><div id="bus"></div></details>
<details class="card" id="device"><summary>STM32F407 串口记录<small id="deviceLabel"></small></summary><div id="serial"></div></details>
<details class="card"><summary>数据来源与核验<small id="sourceLabel"></small></summary><div id="sources"></div></details>
<footer>空格 播放 / 暂停　 ·　 ← → 逐帧　 ·　 ↑ ↓ 上下事件<span class="wide">　　 画面与报告均内嵌于本地文件</span></footer></main>'''


SCRIPT = r"""'use strict';
const $ = id => document.getElementById(id);
const d=JSON.parse($('data').textContent), v=$('video'), canvas=$('overlay'), ctx=canvas.getContext('2d');
const [W,H]=d.size, fps=30, groups=['box','mask'];
let geom=d.events[0]?.geometry??'box', list=[], cursor=1, active=-1, total=d.last, blocked=false;
function add(parent,tag,value,cls=''){
  const el=document.createElement(tag); el.className=cls; el.textContent=value; parent.append(el);return el;
}
const msg={
  APPROACH:'接近',GRASP_CANDIDATE:'抓取候选',MOVE:'移动',PLACE:'放置候选',UNKNOWN:'无法判断',CANCELLED:'已取消',
  HAND_LOST:'手部轨迹丢失',TARGET_HELD_BY_OTHER_HAND:'目标已关联其他手',TARGET_ID_CONFLICT:'目标身份冲突',
  AMBIGUOUS_TARGET:'存在多个候选目标',TARGET_UNRELIABLE:'目标轨迹不可靠',OBSERVATION_GAP:'观测不连续',
  MISSING_TASK_EVIDENCE:'缺少任务所需的起点、目标区域和标定轨迹证据，无法判断物体是否按要求到达目标。',
  INVALID_CALIBRATION:'标定无效，无法核对目标所在的桌面区域。',HAND_CLEARANCE_UNCONFIRMED:'无法确认放置时的手已经离开。',
  instruction:'任务指令',target_candidates:'目标候选',left_mm:'起始区域',red_mm:'目标区域',on_plane_ranges:'桌面接触区间',
  operation_ended:'操作结束信号',decision_t_s:'判定时刻',calibration:'桌面标定',
  TRACKED_HAND_CLEAR:'已观测到放置手与目标在画面中分离。二维分离不能单独证明物体已经松开。',
  VISIBLE_HANDS_CLEAR_UNCONFIRMED:'可见的手与目标已分离，但无法连续确认放置手已离开。',
  NO_CLEARANCE_EVIDENCE:'没有足够的手物分离证据。',OPERATOR_CANCELLED:'操作员已取消任务。'
};
const label=k=>Object.hasOwn(msg,k)?msg[k]:k;
const pad=n=>String(n).padStart(2,'0');
const clock=t=>pad(Math.floor(t/60))+':'+pad(Math.floor(t%60));
const at=i=>clock((i-1)/fps)+'.'+pad(Math.floor((i-1)%fps*100/fps));
const s=d.task.status;
$('status').textContent=({UNKNOWN:'任务结果待确认',COMPLETED:'任务已完成',NOT_COMPLETED:'任务未完成',CANCELLED:'任务已取消'})[s]??'任务判断';
$('tag').textContent=s;$('reason').textContent=label(d.task.reason);
$('signal').classList.toggle('ok',s==='COMPLETED');
$('session').textContent=d.session+'  /  G'+d.generation;
$('stage').style.aspectRatio=W+'/'+H;$('player').style.setProperty('--ratio',W/H);
canvas.width=W*2;canvas.height=H*2;ctx.scale(2,2);
function mark([id,b,known],hand){
  const [x,y,r,bottom]=b,color=hand?'#ffcf71':'#62f1db',title=(hand?'手 '+id:'目标 #'+id)+(hand||known?'':' ?');
  ctx.strokeStyle=color;ctx.lineWidth=1.6;ctx.setLineDash(hand||!known?[5,3]:[]);
  ctx.strokeRect(x,y,r-x,bottom-y);ctx.font='bold 11px system-ui';
  const w=ctx.measureText(title).width+12,left=Math.max(0,Math.min(W-w,x)),top=y>=18?y-18:Math.max(0,y);
  ctx.fillStyle=color;ctx.fillRect(left,top,w,18);ctx.fillStyle='#092725';ctx.fillText(title,left+6,top+13);
}
function paint(i,focus=-1){
  cursor=Math.max(1,Math.min(i,total));const f=d.frames[cursor];
  ctx.clearRect(0,0,W,H);
  if(f && !blocked){
    if($('showObjects').checked) f.objects.forEach(o=>mark(o,false));
    if($('showHands').checked) f.hands.forEach(h=>mark(h,true));
  }
  $('frame').textContent='F'+cursor+' / '+total+(f?'':' · 缺帧');
  $('clock').textContent=clock((cursor-1)/fps)+' / '+clock(total/fps);
  $('seek').value=cursor;
  if(focus<0) list.forEach((e,j)=>{if(e.frame_id<=cursor) focus=j});
  if(active!==focus){
    active=focus;
    const container=$('events');
    [...container.children].forEach((el,j)=>el.setAttribute('aria-current',j===active));
    const el=container.children[active];
    if(el&&!v.paused)container.scrollTop=el.offsetTop-container.offsetTop-60;
  }
}
function go(i,j=-1){
  if(blocked)return;
  v.pause();paint(i,j);v.currentTime=(cursor-1+0.1)/fps;
}
function warn(reason){
  blocked=true;v.pause();$('warning').hidden=false;$('warning').textContent=reason;paint(cursor);
}
function toggle(){
  if(blocked)return;
  if(!v.paused){v.pause();return}
  if(v.ended)v.currentTime=0;
  v.play().catch(e=>{if(e.name!=='AbortError')warn('无法播放，请使用支持 H.264 的浏览器。')});
}
function controls(){
  $('symbol').setAttribute('d',v.paused?'M5 3l12 7-12 7Z':'M4 3h4v14H4ZM12 3h4v14h-4Z');
}
function following(_,meta){
  if(!v.paused&&!v.seeking){
    const i=meta?Math.round(meta.mediaTime*fps)+1:Math.floor(v.currentTime*fps)+1;
    if(cursor!==i)paint(i);
  }
  if(v.requestVideoFrameCallback)v.requestVideoFrameCallback(following);else requestAnimationFrame(following);
}
function metadata(){
  total=Math.round(v.duration*fps);
  if(!Number.isFinite(total)||total<d.last||v.videoWidth!==W||v.videoHeight!==H){
    total=d.last;warn('视频尺寸或时长与轨迹不匹配，已停用叠加和定位。');return;
  }
  $('seek').max=total;render();
}
v.onloadedmetadata=metadata;v.onplay=v.onpause=controls;
v.onended=()=>paint(total);
v.onerror=()=>warn('无法解码视频，请确认文件有效且浏览器支持 H.264。');
$('play').onclick=$('stage').onclick=toggle;
$('prev').onclick=()=>go(cursor-1);$('next').onclick=()=>go(cursor+1);
$('seek').oninput=e=>go(Number(e.target.value));$('speed').onchange=e=>v.playbackRate=Number(e.target.value);
$('showObjects').onchange=$('showHands').onchange=()=>paint(cursor,active);
$('full').hidden=!document.fullscreenEnabled;
$('full').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('player').requestFullscreen();
document.addEventListener('keydown',e=>{
  if(e.altKey||e.ctrlKey||e.metaKey||e.target.matches('select, input, summary'))return;
  if(e.key===' '){toggle()}
  else if(e.key==='ArrowLeft')go(cursor-1);
  else if(e.key==='ArrowRight')go(cursor+1);
  else if(['ArrowUp','ArrowDown'].includes(e.key)&&list.length){
    const n=Math.max(0,Math.min(list.length-1,active+(e.key==='ArrowUp'?-1:1)));
    go(list[n].frame_id,n);$('events').children[n].scrollIntoView({block:'nearest'});
  }else return;
  e.preventDefault();
});
function render(){
  const root=$('events');root.replaceChildren();active=-1;
  document.querySelectorAll('.tick').forEach(el=>el.remove());
  groups.forEach(key=>$(key).setAttribute('aria-pressed',geom===key));
  list=d.events.filter(e=>e.geometry===geom);$('count').textContent=list.length+' 条';
  if(!list.length)add(root,'p','该方法没有输出事件。','note');
  list.forEach((e,j)=>{
    const row=add(root,'button','','event'+(e.kind==='UNKNOWN'?' warn':''));
    add(row,'time',at(e.frame_id));add(row,'i','','dot');
    const body=add(row,'span','');add(body,'strong',label(e.kind));
    add(body,'small',e.hand_id+' · '+(e.track_id>0?'目标 #'+e.track_id:'目标未定')+(e.reason?' · '+label(e.reason):''));
    row.title=e.event_id;row.onclick=()=>go(e.frame_id,j);
    const tick=add($('rail'),'i','','tick');tick.style.left=((e.frame_id-1)/Math.max(1,total-1)*100)+'%';
  });
  evidence();paint(cursor);
}
groups.forEach(k=>$(k).onclick=()=>{geom=k;render()});
function evidence(){
  const root=$('evidence');root.replaceChildren();
  const title=add(root,'div','','row');add(title,'h2','任务证据');add(title,'code',d.task.reason,'muted');
  if(Array.isArray(d.missing)&&d.missing.length)add(root,'p','缺少的输入　'+d.missing.map(label).join('、'),'muted');
  const observations=d.observations.filter(o=>o.geometry===geom);
  if(!observations.length)add(root,'p','当前方法没有可供核对的放置后分离记录。','muted');
  for(const o of observations){
    const e=list.find(e=>e.event_id===o.place_event_id);
    const block=add(root,'div','');
    const ids=o.reliable_ids?.length?'，窗口内可连续核对的手部轨迹为 '+o.reliable_ids.join('、'):'';
    add(block,'strong','放置候选关联 '+(o.place_hand_id??e.hand_id)+ids);
    add(block,'p',label(o.status)+(o.reason?' '+label(o.reason):''),'muted');
    if(o.first_frame)add(block,'p','核对窗口 F'+o.first_frame+' – F'+o.last_frame+' · '+o.samples+' 帧','muted');
    const jump=(i,title)=>{if(i)add(block,'button',title+'  '+at(i)+' ↗').onclick=()=>{go(i);$('player').scrollIntoView({block:'nearest'})}};
    jump(e.frame_id,'查看放置候选');jump(o.first_frame,'查看分离窗口');
  }
  if(d.ground.selection!=null){
    const g=d.ground;
    add(root,'div','单帧语义选择　'+(g.selection==='UNKNOWN'?'未选定':'目标 #'+g.selection)+'　'+(g.reason??'')+
      (Number.isFinite(g.elapsed_ms)?' · '+g.elapsed_ms.toFixed(1)+' ms':'')+'。该结果不决定任务是否完成。','muted');
  }
}
function sources(){
  if(d.industrial){
    const b=d.industrial,div=$('bus');
    $('industrial').hidden=false;
    $('busLabel').textContent='虚拟 CAN · Modbus RTU 模拟 · '+b.scenarios.length+' 项符合预期';
    add(div,'p','这里使用独立的模拟场景，和上方视频没有时间对应关系。未接入物理总线，未发送执行指令。');
    add(div,'p','C 与 Python 对照核验 '+b.checked+' 笔事务。应用层接受 '+b.accepted+' 笔，拦截 '+(b.checked-b.accepted)+' 笔异常。','muted');
    const table=add(div,'table',''),head=add(table,'tr','');
    ['视觉场景','CAN 节点','Modbus 输入','联合判断'].forEach(s=>add(head,'th',s));
    const labels={correct:'正确放置',wrong_object:'拿错物品',held:'仍握持',occluded:'遮挡',cancelled:'人工取消',
      READY:'就绪',OFFLINE:'离线',STALE:'心跳过期',CONFIRMING:'确认中',before_wrap:'未占位',recovery:'已占位',
      late:'响应超时',duplicate:'重复计数',crc:'校验失败',fault:'传感器故障',
      CONFIRMED:'确认完成',HOLD:'暂缓确认',CANCELLED:'已取消',NOT_COMPLETED:'未完成'};
    for(const s of b.scenarios){
      const row=add(table,'tr','');
      [s.vision,s.can,s.rtu,s.status].forEach(k=>add(row,'td',Object.hasOwn(labels,k)?labels[k]:k));
    }
  }
  const dev=d.serial,r=dev.rtt,p=$('serial'),q=$('sources');
  if(!r)$('deviceLabel').textContent='未提供串口记录';
  else{
    $('deviceLabel').textContent=(dev.mode==='PTY_SIMULATION'?'PTY 模拟 · ':'独立采集 · ')+dev.sessions.length+' 个会话 · 与视频不同期';
    add(p,'p','串口日志与视觉片段没有共同时间轴。协议 v1 没有启动标识，会话切换只能证明重新握手，无法单独确认硬件复位。');
    if(dev.time_requests!=null)add(p,'p','时间请求 '+dev.time_requests+'　接受 '+(dev.time_accepted??'—')+
      '　拒绝 '+(dev.time_rejected??'—')+'　超时 '+(dev.time_timeouts??'—'));
    add(p,'p','日志审核 '+(dev.status??'—')+'　主机往返时间（含排队及 MCU 处理）　样本 '+(r.n??'—')+
      ['50','95','99'].map(k=>'　P'+k+' '+(Number.isFinite(r['p'+k+'_us'])?r['p'+k+'_us']+' μs':'—')).join(''),'muted');
    const table=add(p,'table',''),head=add(table,'tr','');
    ['代次','会话 ID','HELLO → ACK (ms)','接受时间对','有效 / 总 IMU 样本'].forEach(k=>add(head,'th',k));
    for(const a of dev.sessions){
      const row=add(table,'tr','');
      [a.generation,a.session_id,a.hello_to_ack_ms,a.accepted_pairs,(a.valid_samples??'—')+' / '+(a.imu_samples??'—')].forEach(x=>add(row,'td',x??'—'));
    }
  }
  $('sourceLabel').textContent=W+' × '+H+' · 30 fps · '+Object.keys(d.frames).length+' 帧轨迹';
  add(q,'p','视觉会话 '+d.session+'　代次 '+d.generation+'。按 30 fps 原始顺序定位。仅显示可见目标，虚线目标框表示身份不确定、尚未确认或存在冲突。手框始终为虚线。');
  add(q,'p','轨迹与事件来自 J05，任务判断来自 J11。手部编号表示算法轨迹，不能据此确认是否为同一个人。画面中的行为候选未经人工真值核验。');
  if(d.ros.total!=null)add(q,'p','ROS 2 离线核验　'+d.ros.storage+' · '+d.ros.total+' 条　'+Object.entries(d.ros.counts??{}).map(([k,n])=>k+' '+n).join(' · ')+'。消息数包含不同几何方法的输出。');
  if(!r)add(p,'p','本次报告未附独立的串口审计结果。');
}
sources();render();if(v.error)v.onerror();else if(v.readyState>=1)metadata();
following();
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'video', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--workcell', type=Path, help='independent J06 synthetic workcell report')
    parser.add_argument('--force', action='store_true', help='replace an existing HTML file')
    args = parser.parse_args()
    try:
        print(json.dumps(build(args.run, args.video, args.out, args.force, args.workcell), ensure_ascii=False))
    except (ValueError, KeyError, OSError, TypeError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
