# V3.1 acceptance ledger

2026-12-30 · [RTX 5070 主机验收](host-5070.md)。40 项 CTest 含 21 项证据测试，无跳过。J04 新留出 10 段，J10/J11 三组共 390 次评分，缓存单独六轮。未进行板端部署。

2026-12-30 · [实板交接](home-2026-12-30.md)与[回归清单](../evidence/2026-12-30/home-checks.json)。Jetson 40 项 CTest、503 项分文件 Python 测试通过，口径有交叉。F407 三个主机配置通过地址与未定义行为检查。

2026-12-30 · [J01 DFL 对照](j01-dfl.md)同晚重建 36.193 → 36.743 AP，命中 652/1,361 不变，GPU P50 4.077 → 4.017 ms。保留 FP16。

2026-12-30 · [展示站](https://21liujj.github.io/EdgeVisionRT/)集成 J04、J14、J06 三组交互式实测记录，保留 12 月 27 日历史对照。

2026-12-30 · [串口续约与稳态](j06-holdover.md)四批 914/914 对，8 次超时后重新关联，跨代各少观测 1 号。900 ms 增 10.02% 发送量，稳态默认不变。

2026-12-30 · [J04 按需补推](j04-union.md)四轮同指纹，补推分支时间 −57.06%，整轮板输入能耗 −57.33%。[J01 缺模型](j01-preflight.md)零发布，下一进程两次恢复。

2026-12-30 · [J01 预检](j01-preflight.md)54,011 条，墙钟遥测缺 9 秒。[J09 平衡](j09-balance.md)提高人体、延后对接。[J12 网格](j12-near.md)6,720 格一致。[J11 正例](j11-completion-audit.md)区分换指令和进度不足。

2026-12-30 · [PTY 故障](j06-pty-faults.md)6 轮，126 次请求，96 对接受。另有 [FreeRTOS/DMA](j06-freertos.md)三种 ARM 构建、环覆盖与背光隔离测试。未刷写。

2026-12-30 · [J04 裁剪复验](j04-continuity.md)14 段 3,069 帧匿名候选一致。[J14 新推理](j14-clearance-audit.md)480 帧、16 事件、SDK 拒绝 0、MCAP 497 条。h3 撤手证据不足，保留 UNKNOWN。

2026-12-30 · [J06 实板重开](j06-reopen.md)链路 299/299 对，交错六轮 274/274 对。新 HELLO 至首次关联中位数 2,086 → 453 ms，B3 首帧前 1 次 CRC 异常。物理复位 A/B 和拔插待验。

2026-12-29 晚 · [J04 小瓶](j04-bottle.md)复核 1982 帧，weak10 在 Jetson 新增 854 个假设、增加 143 个同类命中，暂不切换。板端 8 项[离线检查](prompts/J06_2026-12-29_home.md)通过。实板对时和拔插仍待测。

2026-12-29 · [J04 机器人目标漏检](j04-robot-misses.md)已完成 14 段离线回放。Jetson 复核组更换检测管线后新增 473 帧、丢失 8 帧。尚未验收整条跟踪、在线时延和任务判断。

2026-12-29 · [J01 双端离线一致性](j01-dual.md)通过。主机 CUDA 对板端 FP16 分别匹配 92/92、198/199。现场 12 图无框真值。在线稳定性独立验收。

2026-12-28 · [同期限错峰对照](j12-rgbd.md)单目首周期交付 6/80 → 80/80，姿态和手响应变慢，保留可选配置。

2026-12-28 · [J12 单目逆深度](j12-rgbd.md)在 Jetson 比较 CPU 和 TensorRT。TUM 顺序正确率 82.90% → 82.82%，P95 246.26 → 8.22 ms。

2026-12-28 · [J09 七项混合短测](j09-vision.md)在同一 TUM 段深度按时由 21/24 升至 24/24，分割请求等待变长。

2026-12-28 · [J12 米制深度图](j12-rgbd.md)接入五种任务配置。TUM 与 Redwood 共 35 对，132/135 框有有效区域读数。

2026-12-28 · [J09 CPU 算子](j09-vision.md)八轮最终框摘要一致，读帧至解码服务 P95 均值少 17.60%，不代表在线吞吐提升。

2026-12-28 · [J09 新增光流、模板和重检对照](j09-vision.md)引入 RoboInter 操作目标框。九段确认集 G 命中 291/1,982，逐帧 292/1,982。

2026-12-28 · [J09 首现诊断](j09-vision.md)复算 77 段，O1 与逐帧参照在杯瓶重新出现时匹配 185/297。

2026-12-28 · [J09 五组对照](j09-scheduling.md)离线数据与定频短测已归档。任务完成召回 0/21，未验收任务完成或长期实时能力。应用 Agent 已暂停。[模块索引](../AGENTS.md)供按需接管。

2026-12-27 · [Jetson 本机诊断 Agent](agent-products.md)已检验本地选证、MCP 与短回放并发。[J13 全帧与 J10 剪枝](j13-flow.md)仅验收离线工程链路，完成判断未通过。J06 硬件范围不变。

2026-12-27 · [端侧感知阶段总结](milestone-2026-12-27.md)汇总新 J 系列的实测、可复算证据和待验项。下方 M 系列记录保留原验收口径。

2026-12-25 · [多模态感知与操作理解路线](aerial-progress.md)已恢复，首轮为 [J01 双端数据与实时基线](aerial-claude.md)。此页保留 M 系列原工程验收。

Hardware checkpoint: 2026-11-16, Asia/Shanghai. This ledger applies to the new
jetson-inference fork. Old M/J/F milestones in the two legacy repositories have
different definitions and are not carried over as completed stages.

| Stage | Current evidence state | Actual result / remaining gate |
|---|---|---|
| M0 environment and audit | board_verified | Locked upstream/gitlinks, real hardware and dependencies collected; Humble vision_msgs 4.1.1 installed without SDK upgrades |
| M1-A unmodified upstream | board_verified (build/camera); blocked (inference) | Build succeeds after missing dev dependency installation; original TensorRT 10 loader crashes; raw failure retained |
| M1-B compatibility repair | board_verified, short runs only | Fixed image, 60s USB inference, restart, negative tensor-name test, two real GPU probes pass |
| M1 longer repaired baseline | board_verified | 1800.6016s process lifetime, 53,898 inference/output calls, normal shutdown; M1-A failure remains a failure |
| M2 capture/task framework | board_verified (baseline gates complete) | Windows 9/9; Jetson sanitizer 11/11. R3 capture 100 cycles/30min, R8 direct-input 60s, R10 shared task API, real GPU timeout/cancel/stop/shutdown, model failure and joint USB recovery all verified. Component source versions remain separate; no final-stack endurance claim |
| M3 model and kernel preparation | board_verified | Matched unchanged UVC build, 155 import CRCs and actual stock rollback pass. 200-image FP16 AP drop 0.047 percentage point, fixed-box match 99.5%; 24 CPU letterbox cases byte-exact; 60s YOLO video, YOLO/SSD seven-case task retests, Windows10/10 and Jetson sanitizer12/12 pass; source and original failures archived |
| M4 UVC extension | board_verified | GPL frame/stream patch, 172 import CRCs, stock/disabled/enabled normal/slow/start-stop matrices, raw traces and parser; real unplug 7.3799s recovery, 1,803 consumed records correlated; actual stock rollback after all phases. Observational overhead only; no driver bug-fix or precise overhead-bound claim |
| M5 CUDA and async optimization | board_verified (numerical/functional and duration/repetition performance); resource comparison pending | 48 preprocess cases and 200-image model gates; real GPU timeline and seven lifecycle cases pass. Five offline configurations ×3×300s, 646,305 completions; raw rows/percentiles verified. Runtime P1; P2 offline. CPU/GPU utilization, per-process RSS and readable-power comparison remain; missing telemetry is explicit |
| M6 ROS2 | board_verified (functional); formal performance pending | Three native Humble packages; actual topics, paired source image, diagnostics, service and Action success/failure/GPU cancel/deadline; slow subscriber and private bag/replay pass. Windows 11/11, target sanitizer13/13. Four 20s exploratory publication comparisons retained; ≥5-minute formal gates remain |
| M7 VLM/Agent | board_verified (partial tool chain); Agent acceptance incomplete | R2 native 15/15 and three ROS packages; real snapshot/same-frame detect/VQA/detector restoration and physical shutdown. Original OOM and planner failures retained; model still chooses incorrect/repeated tools. Fixed 22 tasks, three complete traces, model-task cancel/deadline/competition and formal resource/interference gates remain |
| M8 system delivery | planned | Live Web/RTSP, bounded logs, deployment and failure recovery; 30min/2h/12h endurance |

The static showcase is documentation, not the M8 live device console. Existing
ROS installation is not project integration. The regression probe uses real GPU
execution but is not a model-accuracy or optimization benchmark.

## Verified checkpoint

- Code repair: `afee2497c7fef43eb8b86f1ad845fbe76a8c5dfe`.
- Evidence: [manifest](https://github.com/21Liujj/jetson-inference/blob/b0a7aaf689f49eaaae157bb496c076a7555c9a44/projects/edgevision/evidence/2026-11-15/manifest.json),
  [complete text logs](https://github.com/21Liujj/jetson-inference/blob/b0a7aaf689f49eaaae157bb496c076a7555c9a44/projects/edgevision/evidence/2026-11-15/raw-text-evidence.zip).
- Commands, results and restrictions: [baseline.md](baseline.md).
- Existing work preserved: [repo-audit.md](repo-audit.md).
- M2 core implementation and limits: [m2-core.md](m2-core.md).
- M2 real capture and original failure/retest: [m2-capture.md](m2-capture.md).
- Shared execution lifecycle and M2 acceptance: [m2-executor.md](m2-executor.md).
- Matched-source UVC build and actual stock rollback: [m3-kernel.md](m3-kernel.md).
- YOLO model and fixed-input accuracy baseline: [m3-model.md](m3-model.md).
- UVC extension and real frame correlation: [m4-uvc-trace.md](m4-uvc-trace.md).
- CUDA numerical regression, memory paths and real timeline: [m5-gpu-pipeline.md](m5-gpu-pipeline.md).
- Five-configuration, three-repeat, five-minute GPU comparison: [formal evidence](https://github.com/21Liujj/jetson-inference/blob/b0a7aaf689f49eaaae157bb496c076a7555c9a44/projects/edgevision/evidence/2026-11-16-gpu-formal/manifest.json).
- ROS2 common control, real data and original runtime-loader failure: [m6-ros2.md](m6-ros2.md).
- Local model/shared tools, actual partial runtime and remaining Agent gates: [m7-agent.md](m7-agent.md).
- Serial upstream GPU input adapter: [m2-inference.md](m2-inference.md).
- Runtime recovery/health and R3 capture endurance: [m2-runtime.md](m2-runtime.md).
- 30-minute repaired baseline: [summary and raw evidence](https://github.com/21Liujj/jetson-inference/blob/b0a7aaf689f49eaaae157bb496c076a7555c9a44/projects/edgevision/evidence/2026-11-15-30min/summary.json).
- Failure/root-cause record: [debugging_journal.md](debugging_journal.md).

## M 系列待补验收 · 与 J 系列业务并行

1. Preserve the verified M5 duration and repetition comparison. Add the missing
   M5 resource data and formal M6 windows (at least 5 min, 3 key repetitions).
2. Integrate the independently tested local Qwen3-VL runtime with bounded shared
   tools, constrained model planning, reports and the fixed 22 tasks documented in M7.
3. Deliver the live console/RTSP, recovery and all final-stack endurance windows.

Historical handoff from 2026-11-16. The M2 gates above have since been recorded.
Continue from the dated [current handoff](learning_checkpoint.md), preserving the
remaining M5–M8 requirements.

First interview checkpoint is the real TensorRT 10 loader failure and repair.
It does not assert that the learner has already mastered the remaining stages.
