'use strict';
const $ = sel => document.querySelector(sel);
const all = sel => Array.from(document.querySelectorAll(sel));
const root = 'https://github.com/21Liujj/EdgeVisionRT/blob/main/projects/edgevision/docs/';
for (const a of all('[data-doc]')) a.href = root + a.dataset.doc + '.md';
for (const a of all('[data-result]')) a.href = new URL('../evidence/2026-12-30/'+a.dataset.result+'.json',root);
const captions = [
 ['餐桌倒料','把白盘里的东西倒进右边的杯子。',
  '终帧最高分的杯子在左侧。要核验这条指令，还得辨认右边的目标杯，跟踪倾倒动作并检查最终状态。'],
 ['咖啡机台面','把物品放在水瓶上。',
  '白杯的位置几乎没变，混合精度的杯子得分却低于显示阈值。任务要求核对水瓶和物品的位置关系，找到杯子只能解释场景。'],
 ['厨房操作台','把白粉相间的杯子放到台面边缘。',
  '这张图里有多个相似的容器。此处对照瓶子分数的变化，任务核验还需定位指定配色的杯子和台面边缘。']
];
const steps = [
 ['J01','轻量检测','同板实测','已完成全量 COCO、168 张留出图的量化对照与单图 CUDA Graph 实验。另有独立的机器人视频回放。'],
 ['J02','相机几何','原位验证','原位 4 点最大误差 3.16 mm。相机移动后需重建桌面映射。'],
 ['J03 – J05','手物感知与事件','离线验证','手腕候选、关键点、掩膜、目标关联与撤手事件已联调。遮挡后身份仍会变化。'],
 ['J06','STM32 与总线','实板 + 模拟','USB 串口实测，CAN 与 Modbus RTU 通过虚拟台架。实物总线、以太网和屏幕仍待联调。'],
 ['J07','SDK 与 ROS 2','离线验证','C++ 消费 480 帧，MCAP 读回 497 条。新版消息的在线发布和慢订阅待验。'],
 ['J08 – J09','跨平台与并发','部分验证','多模型干扰、帧龄、整板能耗和热稳态需要统一负载复测。'],
 ['J10 – J11','语义与任务判断','双端独立回放','Jetson 六帧基线漏掉 21 个完成任务。另在 RTX 5070 评估提示、视觉剪枝和特征缓存。'],
 ['J12','深度与位姿','待验证','尚未验证 RGB-D 配准或六自由度位姿。'],
 ['J13','公开机器人数据','已接入','光轮智能双视角动作与状态检查，RoboReward 的 DROID 子集进度评分。'],
 ['J14','交付与回归','部分验证','CPU 缓存回放 38,400 帧，不能代替相机与 GPU 的在线长稳。'],
 ['J15','机器人执行','未开展','未控制真实机械臂，已展示的评分不触发动作。']
];
$('#stageList').innerHTML = steps.map(s=>'<div class="stage"><b>'+s[0]+'</b><strong>'+s[1]+'</strong><span>'+s[2]+' · '+s[3]+'</span></div>').join('');
let scenario=0, engine=0, profile=0;
const press = (selector,index)=>all(selector+' button').forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
const pair = (selector,fn)=>all(selector+' button').forEach((b,i)=>b.onclick=()=>fn(i));
const grade = v=>v==='UNKNOWN'?'拒答':v+' / 5';
const pipeline=[
 ['01','视频输入','USB  /  DROID','Jetson · UVC · V4L2','分开验证采集与算法','USB 相机检查缓冲归还、丢帧和帧龄。固定的公开机器人视频用于复现漏检与任务评分，让每个模型看到同一段操作。','j13-public','M3 6h13v12H3z M16 10l5-3v10l-5-3z'],
 ['02','物体感知','TensorRT','Jetson · RTMDet-Ins','按需补算小物体','先跑全图，再决定是否补算中央裁剪。14 段视频上保留原策略的逐帧候选，补推从 3,069 次减到 1,288 次。候选一致仍可能漏掉目标。','j04-union','M3 9V3h6 M15 3h6v6 M21 15v6h-6 M9 21H3v-6 M8 8h8v8H8z'],
 ['03','语义复核','Qwen3-VL','Jetson · EdgeQwen','根据指令判断任务进度','在 130 条任务上，板端六帧方案没能认出 21 个完成样本中的任何一个。将同一视频换指令，再将同一指令换成较短片段，分别检查模型对目标和进度的区分能力。','j11-completion-audit','M3 4h18v13H9l-5 4v-4H3z M7 9h10 M7 13h6'],
 ['04','结果交付','C++  /  ROS 2','SDK · MCAP · 离线回放','保留证据不足的结果','同一段 480 帧回放中，原来的手消失，新编号的手离开画面。系统无法证明两次观测来自同一只手，因此保留 UNKNOWN。','j14-clearance-audit','M12 2l10 5-10 5L2 7z M2 12l10 5 10-5 M2 17l10 5 10-5'],
 ['05','设备对时','STM32F407','独立台架 · UART','重开串口后何时恢复对时？','在实板上只改变启动时前两次对时的请求间隔。逐轮查看从 HELLO 到首次时钟关联的时间、应答延迟和串口发送开销。','j06-reopen','M2 12h5l3-8 4 16 3-8h5']
];
$('#flow').innerHTML=pipeline.map(([n,label,tech,,,,,path])=>
 '<button><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linejoin="round" aria-hidden="true"><path d="'+path+'"/></svg><span>'+n+'</span><strong>'+label+'</strong><small>'+tech+'</small></button>').join('');
function describe(i){
 const [,,,meta,title,body,doc]=pipeline[i];
 press('#flow',i);
 $('#nodeMeta').textContent=meta;
 $('#nodeTitle').textContent=title;
 $('#nodeInfo').textContent=body;
 $('#nodeDoc').href=root+doc+'.md';
}
pair('#flow',describe);
describe(1);

let timer, position=5;
const play=$('#play');
$('#frames').innerHTML=Array.from({length:6},(_,i)=>
 '<button aria-label="采样帧 '+(i+1)+'" style="background-position:'+((i%3)*50)+'% '+(i<3?0:100)+'%"></button>').join('');
function stop(){
 clearTimeout(timer);
 timer=null;
 play.textContent='▶';
 play.title='播放六帧';
 play.setAttribute('aria-label',play.title);
}
function drawFrame(i){
 position=i;
 const last=i===5, item=evidence.cases[scenario], pred=item.engines[engine];
 press('#frames',i);
 $('#image').style.visibility=last?'visible':'hidden';
 $('#sampleFrame').hidden=last;
 $('#sampleFrame').style.backgroundPosition=(i%3)*50+'% '+(i<3?0:100)+'%';
 $('#bbox').hidden=!last;
 $('#badge').textContent=last?'FRAME '+item.frames+' / '+item.frames:'SAMPLE 0'+(i+1)+' / 06';
 $('#caseNote').textContent=last?(pred.lcd?'实线为最高分框，超过 0.25 阈值':'虚线为候选，未通过 0.25 阈值'):'六帧回放 · 切换精度查看终帧检测';
}
pair('#frames',i=>{stop();drawFrame(i)});
function tick(){
 drawFrame((position+1)%6);
 if(position===5){stop();return}
 timer=setTimeout(tick,820);
}
play.onclick=()=>{
 if(timer){stop();return}
 play.textContent='Ⅱ';
 play.title='暂停回放';
 play.setAttribute('aria-label',play.title);
 tick();
};
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});

function showCase(i){
 stop();
 scenario=(i+captions.length)%captions.length;
 const item=evidence.cases[scenario], title=captions[scenario];
 const pred=item.engines[engine], valid=Boolean(pred.lcd);
 const img='./media/'+item.row+'-last.jpg';
 $('#image').src=img; $('#image').alt=title[0]+'，机器人终帧';
 $('#pairImg').src=img;
 $('#page').textContent='0'+(1+scenario)+' / 03';
 $('#frameid').textContent='/ '+item.row;
 $('#caseName').textContent=title[0]+' · '+(item.target==='cup'?'杯子':'瓶子');
 $('.viewer').style.setProperty('--film','url("./media/'+item.row+'-six.jpg")');
 drawFrame(5);
 const [x,y,w,h]=pred.box;
 for(const box of [$('#bbox'),$('#mirror')]){
  box.classList.toggle('dim',!valid);
  Object.assign(box.style,{left:x/7.68+'%',top:y/3.84+'%',width:w/7.68+'%',height:h/3.84+'%'});
  box.querySelector('strong').textContent=item.target.toUpperCase()+' '+pred.score.toFixed(3);
 }
 $('#strip').src='./media/'+item.row+'-six.jpg';
 $('#sample').textContent='DROID / '+item.row+' · '+item.frames+' FRAMES';
 $('#instruction').textContent=title[1]; $('#explain').textContent=title[2];
 $('#scores').innerHTML=['终帧','六帧','参考'].map((s,j)=>'<span>'+s+' <b>'+grade(item.grades[j])+'</b></span>').join('');
 press('#examples',scenario);press('#engines',engine);press('#pairModes',engine);
 $('#lcdtitle').textContent='网页 · '+item.row;
 $('#frameCode').textContent='演示代次 1 · 序号 '+pred.seq;
 const c=$('#lcd').getContext('2d');c.setTransform(2,0,0,2,0,0);c.clearRect(0,0,320,240);
 c.fillStyle='#0a1b20'; c.fillRect(0,40,320,160);
 c.strokeStyle='#193038';c.lineWidth=.5;
 for(let x=0;x<=320;x+=20)c.strokeRect(x,40,1,160);
 for(let y=40;y<=200;y+=20)c.strokeRect(0,y,320,1);
 c.font='bold 12px Consolas,monospace';c.fillStyle='#aecbd1';
 c.fillText('EDGEVISION   /   DP 01',14,24);c.fillText('SEQ '+pred.seq,254,24);
 c.fillStyle='#66e8c6';
 if(valid){
  c.strokeStyle=c.fillStyle;c.lineWidth=1.5;c.strokeRect(...pred.lcd);
  c.fillText(item.target.toUpperCase()+' '+pred.score.toFixed(3),pred.lcd[0],pred.lcd[1]-8);
 }else{c.textAlign='center';c.fillText('NO BOX   /   CLEARED',160,124);c.textAlign='start'}
 c.fillText(valid?'TARGET VALID':'CLEAR',14,225);c.fillText('320 x 240',240,225);
}
$('#examples').innerHTML=captions.map(v=>'<button>'+v[0]+'</button>').join('');
pair('#examples',showCase);pair('#engines',setMode);pair('#pairModes',setMode);
function setMode(i){engine=i;showCase(scenario)}
$('#prev').onclick=()=>showCase(scenario-1);
$('#next').onclick=$('#swap').onclick=()=>showCase(scenario+1);
showCase(0);
function chart(title,a,b,unit,digits){
 return '<div class="chart">'+title+[a,b].map(v=>'<div class="barrow"><div><i style="width:'+v/Math.max(a,b)*100+'%"></i></div>'+v.toFixed(digits)+unit+'</div>').join('')+'</div>';
}
$('#compare').innerHTML=chart('检测 AP50–95 · 越高越好',38.66,36.07,'%',2)+chart('GPU 计算 P50 · 越低越好',3.982,4.082,' ms',3)+chart('引擎文件大小 · 越低越好',9.0289,6.041548,' MB',2);
$('#clockbars').innerHTML=chart('原间隔 1,000 ms  /  启动间隔 200 ms',2022.855,417.558,' ms',1);
const number=n=>n.toLocaleString('en-US');
const bottles=trials.bottles;
$('#frameTotal').textContent=' / '+number(bottles.frames)+' 帧有瓶框';
$('#baseFrames').textContent='强框 '+bottles.strong+' 帧';
$('#strong').style.width=bottles.strong/bottles.frames*100+'%';
$('#clipNote').textContent='RoboInter-DROID 共 '+bottles.clips+' 段。相邻副候选框的 IoU 低于 0.30 记一次跳变。有框帧数不能衡量目标召回率。';
function showProposals(i){
 const {added,jumps,adjacent}=bottles.variants[i];
 const methods=['无强框时补一个全图弱候选。','要求弱候选与前帧小瓶框重叠，复用全图推理。','全图缺候选时用中央裁剪补充，本轮每帧多推理一次。'];
 press('#proposals',i);
 $('#available').textContent=number(bottles.strong+added);
 $('#added').style.width=added/bottles.frames*100+'%';
 $('#extraFrames').textContent='新增 '+number(added)+' 帧';
 $('#jumpRate').textContent=methods[i]+number(adjacent)+' 对相邻副候选中，'+jumps+' 对发生跳变（'+(100*jumps/adjacent).toFixed(1)+'%）。';
}
pair('#proposals',showProposals);showProposals(1);
const hand=trials.clearance;
$('#replayNote').textContent='J14 · 单瓶实拍回放，共 '+hand.frames+' 帧。系统在第 '+hand.near[0]+' 帧发现放置候选。';
for(const [frames,text] of [
 [hand.near.join('–'),'h3 的手框与瓶框间距始终为 0 像素。'],
 [hand.weak.join('、'),'h3 只有 '+hand.points.join(' 和 ')+' 个有效关键点，均不足 5 个。'],
 [hand.window.join('–'),'h6 连续远离瓶框，最小间距为 '+hand.gap+' 像素。']
]){
 const item=document.createElement('li'), label=document.createElement('b');
 label.textContent=frames+' 帧';item.append(label,text);$('#handTrace').append(item);
}
function showEndpoint(i){
 const series=trials.reopen.metrics[i], scale=i===1?1000:1, digits=i===1?3:0, unit=i===2?' 条':' ms';
 const values=series.map(rows=>rows.map(n=>n/scale));
 const [a,b]=values.map(rows=>[...rows].sort((x,y)=>x-y)[1]);
 const labels=['从收到首条 HELLO 到首次观察到时钟关联。探针约每 100 ms 报告一次状态。','从第一个对时请求排队到第三个完整应答，不包含握手等待。','收到首条带时刻估计的 IMU 样本前，有多少条样本没有时间估计。已知偏差仍阻止融合。'];
 press('#endpoints',i);
 $('#saved').textContent=(i===2?'减少 ':'提前 ')+number(a-b);
 $('#savedUnit').textContent=unit;
 $('#reopenBars').innerHTML=chart('每组三轮中位数',a,b,unit,digits);
 $('#endpoint').textContent=labels[i];
 $('#trialUnit').textContent='轮次 /'+unit;
 $('#rawTrials').innerHTML=values[0].map((_,j)=>'<tr><td>第 '+(j+1)+' 轮</td>'+values.map(v=>'<td>'+v[j].toFixed(digits)+'</td>').join('')+'</tr>').join('');
}
const serial=trials.reopen;
$('#reopenNote').textContent='六轮 '+serial.requests+' 次请求全部配对。发送量从 '+number(serial.tx[0])+' 增至 '+number(serial.tx[1])+' 字节。B3 首条 HELLO 前出现一次 CRC 错误。';
pair('#endpoints',showEndpoint);showEndpoint(0);
const compact=name=>name.includes('Reformatting CopyNode')?'Reformat · '+name.split(' to ').pop().slice(0,21):name.replaceAll('PWN(','').replace(/model\.[^ ]+weight_quantized \+ /,'').replace(/\/model\./g,'M').split(' + ')[0].slice(0,28);
function showLayers(i){
 profile=i;press('#profile',i);
 const arr=evidence.layers[i];
 $('#layercount').textContent=arr.length+' 个条目 · 耗时前五';
 $('#layers').innerHTML=arr.slice(0,5).map(([name,ms],j)=>'<div class="layersmall"><span>'+(j+1)+'</span><div>'+compact(name)+'</div><b>'+ms.toFixed(4)+'</b></div>').join('');
}
pair('#profile',showLayers);showLayers(0);
function find(){
 const query=$('#search').value.toLowerCase().trim(), box=$('#results');box.replaceChildren();
 const rows=evidence.layers[profile].filter(([name])=>name.toLowerCase().includes(query));
 $('#dlgtitle').textContent=(profile?'INT8 混合':'FP16')+' · '+rows.length+' 个引擎条目';
 if(!rows.length)box.textContent='没有匹配的层，请尝试其他名称。';
 for(const [name,ms] of rows){
  const d=document.createElement('div'), b=document.createElement('b');b.textContent=ms.toFixed(5)+' ms';d.append(document.createTextNode(name),b);box.append(d);
 }
 box.scrollTop=0;
}
$('#inspect').onclick=()=>{$('#search').value='';find();$('#dialog').showModal();$('#search').focus()};
$('#close').onclick=()=>$('#dialog').close();$('#search').oninput=find;
const links=all('nav a');
function active(){
 const visible=links.filter(a=>$(a.hash).getBoundingClientRect().top<window.innerHeight*.33);
 const last=window.innerHeight+window.scrollY>=document.documentElement.scrollHeight-3;
 const focus=last?links.at(-1):visible.at(-1)||links[0];
 links.forEach(a=>a.classList.toggle('active',a===focus))
}
window.addEventListener('scroll', active, {passive:true});active();

function showHost(i){
 const r=trials.host.variants[i];
 const commentary=[
  '完整权重也会犹豫。65 条指令得到评分，其余均为明确拒答，没有格式错误。',
  '提示模型核对最终状态后识别出两个完成任务，同时错报六次，仍需人工复核。',
  '将 24 层视觉前馈网络的宽度从 4,096 缩到 3,968 后，模型在 120 条指令上拒答。保留完整权重。'
 ];
 press('#hostModes',i);
 $('#hostStats').innerHTML=[['有效回答',r.answered,130],['等级正确',r.correct,130],['识别完成',r.tp,21],['误报完成',r.fp,109]]
   .map(([k,v,n])=>'<div><dt>'+k+'</dt><dd>'+v+'<small> / '+n+'</small></dd></div>').join('');
 $('#verdict').textContent=commentary[i];
}
pair('#hostModes',showHost);
showHost(0);
const [beforeMs,afterMs]=trials.host.times;
$('#cacheSaving').textContent='−'+(100*(beforeMs-afterMs)/beforeMs).toFixed(2)+'%';
$('#timings').innerHTML=chart('每轮请求耗时之和',beforeMs/1000,afterMs/1000,' s',3);
$('#hostProposals').innerHTML=trials.host.hits.map((v,i)=>
 '<div><span>'+['仅强框','小瓶弱框','三类最高分','三类学习排序'][i]+'</span><div><i style="width:'+(v/Math.max(...trials.host.hits)*100)+'%"></i></div><b>'+v+' 帧</b></div>').join('');
