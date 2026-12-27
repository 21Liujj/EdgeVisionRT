'use strict';
const $ = sel => document.querySelector(sel);
const all = sel => Array.from(document.querySelectorAll(sel));
const root = 'https://github.com/21Liujj/EdgeVisionRT/blob/main/projects/edgevision/docs/';
for (const a of all('[data-doc]')) a.href = root + a.dataset.doc + '.md';
const captions = [
 ['餐桌倒料','把白盘里的东西倒进右边的杯子。',
  '终帧最高分的杯子在左侧。要核验这条指令，还得辨认右边的目标杯，跟踪倾倒动作并检查最终状态。'],
 ['咖啡机台面','把物品放在水瓶上。',
  '白杯的位置几乎没变，混合精度的杯子得分却低于显示阈值。任务要求核对水瓶和物品的位置关系，找到杯子只能解释场景。'],
 ['厨房操作台','把白粉相间的杯子放到台面边缘。',
  '这张图里有多个相似的容器。此处对照瓶子分数的变化，任务核验还需定位指定配色的杯子和台面边缘。']
];
const steps = [
 ['J01','轻量检测','同板实测','已完成全量 COCO、168 张留出图的量化对照与单图 CUDA Graph 实验。机器人逐帧检测待验。'],
 ['J02','相机几何','原位验证','原位 4 点最大误差 3.16 mm。相机移动后需重建桌面映射。'],
 ['J03 – J05','手物感知与事件','离线验证','手腕候选、关键点、掩膜、目标关联与撤手事件已联调。遮挡后身份仍会变化。'],
 ['J06','STM32 与总线','实板 + 模拟','USB 串口实测，CAN 与 Modbus RTU 通过虚拟台架。实物总线、以太网和屏幕仍待联调。'],
 ['J07','SDK 与 ROS 2','离线验证','C++ 消费 480 帧，MCAP 读回 497 条。新版消息的在线发布和慢订阅待验。'],
 ['J08 – J09','跨平台与并发','部分验证','多模型干扰、帧龄、整板能耗和热稳态需要统一负载复测。'],
 ['J10 – J11','语义与任务判断','板端回放','390 次模型请求。六帧对进度有帮助，仍未正确识别 21 个完全完成的任务。'],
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
function showCase(i){
 scenario=(i+captions.length)%captions.length;
 const item=evidence.cases[scenario], title=captions[scenario];
 const pred=item.engines[engine], valid=Boolean(pred.lcd);
 const img='./media/'+item.row+'-last.jpg';
 $('#image').src=img; $('#image').alt=title[0]+'，机器人终帧';
 $('#pairImg').src=img;
 $('#page').textContent='0'+(1+scenario)+' / 03';
 $('#frameid').textContent='/ '+item.row;
 $('#caseName').textContent=title[0]+' · '+(item.target==='cup'?'杯子':'瓶子');
 $('#caseNote').textContent=valid?'实线为最高分框，超过 0.25 阈值':'虚线为候选，未通过 0.25 阈值';
 $('#badge').textContent='FRAME '+item.frames+' / '+item.frames;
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
