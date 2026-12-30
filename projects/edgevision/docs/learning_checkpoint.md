# EdgeVisionRT · 学习与开发交接

2026-12-30 · [主机交接](host-5070.md)。接手时先区分旧板端与新主机的六帧清单。复核候选池上限和排序损失，按 21 个完成与 109 个未完成样本分别报告。检查同图缓存何时有效。

2026-12-30 · [当晚交接](home-2026-12-30.md)列出逐项结论、设备保留状态、回退方式与八个阶段提交。优先补独立留出、IMU 偏差与缺少的物理验收，避免重复执行已完成的短测。

2026-12-30 · [量化消融](j01-dfl.md)先核查 168 张图的分类负对照，再看 77 张终帧和层开销。只和历史引擎比较会把重新构建的差异算入改写。

2026-12-30 · 展示站同时保留旧 data.js 与 12 月 30 日 results.js。从根目录运行 `python3 -B showcase/build_results.py` 核对后者。三处交互的分母分别是 3,069 帧、480 帧与 6 轮重开。

2026-12-30 · 用 [J06 同口恢复](j06-holdover.md)解读三秒租约和三秒滑动窗口的区别。代内缺号、换代缺号与收到但无时间估计要分别统计。

2026-12-30 · [J04](j04-union.md)先确认全图优先与 union10 一致性，再决定是否省去中心裁剪。对照[模型缺失和恢复](j01-preflight.md)解释采集、推理状态与停止时丢弃的差异。

2026-12-30 · 查看 [30 分钟预检](j01-preflight.md)分钟表。按[调度代价](j09-balance.md)选优先级，分开[近景](j12-near.md)与通行结论。复核 [J11 对照组](j11-completion-audit.md)后再测目标与终点关系。

2026-12-30 · [独立 F407 目标](j06-freertos.md)仅供协议与静态分配验证。现用板没有背光扩展。重放 [PTY 故障矩阵](j06-pty-faults.md)后再考虑扩大实板覆盖。

2026-12-30 · 先复看 [J04 候选连续性](j04-continuity.md)与 [J05 撤手断点](j14-clearance-audit.md)。候选跳变和空帧无法单独说明同一目标持续存在，禁止用 h6 补写 h3。

2026-12-30 · [重开 A/B](j06-reopen.md)先核验启动窗口，再对照[IMU 审计](j06-imu.md)。29,874 条线上有效，主机 KnownBias 全部拒用。检查首次关联后的间歇无估计，不调低三对门槛。

2026-12-29 晚 · [Jetson 与 F407 交接单](prompts/J06_2026-12-29_home.md)。优先对时 A/B 与重握手。板端有匿名小瓶结果，复核[候选代价](j04-bottle.md)时保留原阈值。

2026-12-29 · [J04 目标框诊断](j04-robot-misses.md)先复盘 29、240 的微小瓶子与 110 的碗，再看同图输入校验。J05 接入前复核类别过滤。J11 的 0/21 来自另一组任务。

2026-12-29 · [J01 双端结果](j01-dual.md)已复算，保留 M3 样例 470924 复习阈值附近的精度差。后续继续定位 J11 完成漏检，应用 Agent 保持暂停。

2026-12-28 · [深度优先的代价](j12-rgbd.md)分开报告 5 Hz 的请求频率、33.33 ms 首周期和 200 ms 截止，按任务选择。

2026-12-28 · [同帧远近](j12-rgbd.md)不能当米数。控制更新频率和响应时限是两个问题，混合短测需分别报告。

2026-12-28 · [业务和视觉任务](robot-vision-use-cases.md)按工业场景列出建议指标。J09 时延计至进程内回调，低频任务可换帧。

2026-12-28 · [缺深度回退](j12-rgbd.md)先核配准、单位与配对，给定框的可用率和实际物距误差分开统计。

2026-12-28 · 离线执行 `python3 -B tools/j09_native_bench.py --verify evidence/2026-12-28/native`，U 回退保留。

2026-12-28 · 复算轻量视觉用 `python3 -B tools/j09_verify_visual.py`。区分逐帧检测参照与真实操作目标框。

2026-12-28 · [首现诊断](j09-vision.md)后只推进轻量感知与非 Agent 调度。后续沿用全量分母，同时查重检开销与标注目标命中。

## 2026-12-28 · 当前交接

先查[模块索引](../AGENTS.md)。两条主线为[轻量视觉和千问](aerial-indoor.md)。已暂停应用 Agent 和相关调度扩展，诊断进程已停，不做 VLA。复算已有数据可执行 `python3 -B evidence/2026-12-28/verify.py`。下一步优先在 J11 独立源轨迹核实目标、容器与释放事件。下方为历史记录。

## 2026-12-27 · 当前优先级

先用 [Agent 命令](agent-products.md)检查进程和资源事件，复算 [J13 全帧、J10 裁剪和 J09 跳检](j13-flow.md)。30 Hz 首轮与复测已做，下一轮测突发复核、过期与执行取消。暂保留 FP16 和逐帧检测作为参考。旧机位映射不可复用到新画面。

先用[公开摘录](../evidence/2026-12-27/README.md)核对[本版结果](milestone-2026-12-27.md)。下一轮按[端侧部署对照](edge-deployment.md)重跑同板 30 FPS 纯检测，然后独立比较定时与事件复核、精度变体、设备启动和驱动。

先复盘[J13 第二轮结果](j13-droid28.md)。从同视频换指令的柜门样例 42113 入手。检查动作、容器、位置关系，解释为什么六帧的平均误差下降仍不能确认任务完成。更详细的分级提示没有改善结果。进一步方案需独立数据验证。

1. 先看[公开数据实验](j13-public.md)。用同一条 DROID 轨迹演示换目标指令和截短视频造成的评分变化。检查指标分母是样例数还是源轨迹数。
2. 对照[离线全流程](j14-replay.md)与[工业台架](j06-workcell.md)复算串口、虚拟 CAN 和 Modbus 证据。接下来验 USB-CAN 实物。硬件链路与机器人数据没有共同时间轴。
3. USB 和 IMX415 用于调试设备链路。当前不需要用户拍摄任务、恢复机位或重做桌面标定。下方实拍笔记用于回顾。

## 2026-12-27 · 从实拍结果继续

1. 查[进度台账](aerial-progress.md)。J01 的 12 张自采和原 16 张已在 Jetson 完成同图对照。保留输入与哈希，在 [5070 复测](j01-host-retest.md)时复用这 28 张。
2. J02 复算时配套使用原机位的 `calibration.yaml`、`current-fit.csv`、`current-holdout.csv`。四个检查点均不参与拟合。当前机位已经变化，按[四点复核说明](j02-desk-check.md)重新建立桌面映射后再量毫米。
3. 按[单瓶回放步骤](j05-real-replay.md)对照第 235、269、416–428、441 帧。解释为什么瓶子静止后仍需检查原手身份。下一轮用独立双瓶、错拿和遮挡样本检查误合并与误报完成。
4. 按[J06 实板记录](j06-hardware.md)复算第 127 次请求，解释为什么 TIME 超时为零仍有一条未配对。复位后不得复用旧的时钟映射。Jetson 的临时驱动和 udev 规则重启后会失效。
5. 先检查相机枚举与当前机位，再做 LED 光学试验。按[J11 离线规则](j11-task-baseline.md)补两只同类杯子与目标区的完整试次。后续按[投递与验证建议](roadmap-2027.md)交付独立消费者和回放。

## 2026-12-25 · 历史检查点

**2026-12-25 · perception-v2 · J01 PARTIAL**　先读[当前进度](aerial-progress.md)、[完整开发任务](aerial-claude.md)及[学习顺序](vision-knowledge.md#focus)。主机与 Jetson 以相同输入建立检测基线，另测真实 USB。首轮 J01-20261225-r1 的板端部分已归档。J01 场景集的板端 TensorRT 对照为 BLOCKED；5070 参考、自采场景、相机参考画面和有画面的 USB 轮待补（问题 EV-J01-001/002/003）。J06 再接 MCU。 J10 是模型优化主线，J11 做任务与质检，J14 验收全系统。

续接：J01 晚间按 [j01-evening.md](j01-evening.md)；J02 实拍按 `templates/j02_capture.md`；J02–J05 结果见
[进度](aerial-progress.md)，问题见 journal EV-J03/J04/J05。
续接：`bash ~/edgevision-evidence/perception/J01/J01-20261225-r1/offline/replay.sh`；缺项与补测命令见同目录 README。

下午优化轮（见[进度](aerial-progress.md)，问题 EV-J01-004、EV-J03-003、EV-J04-003/004、EV-J05-002/003）：
推荐路径为 `rtmdet_post.py` 的 gpu-pre、`tracking_reid.py`、`tools/j05_pipeline.py`。各 run 目录有 README。
下一步：19:00 后实采 J01 的 12 张图；5070 按 [j01-host-retest.md](j01-host-retest.md) 复测；手部检测换模型或重训是 J03 的主要缺口。
工具入口：`tools/j01_dataset.py`、`j01_host_reference.py`、`j01_compare.py`、`j01_stats.py`、`j01_usb_run.sh`、`j01_replay.sh`，测试 `tests/test_j01_tools.py`。

本轮练习从 DQ 到物理完成追一帧，手算分位数，解释回放与在线测量的差异。

## 历史检查点 · 2026-11-16

### 当时的安排（历史记录）

今晚不再连接Jetson，明天外出，周四面试；可能周四以后继续Jetson，并从周四开始RK3588。
收尾同步后停止开发，等用户明确续做。不要自动启动测试、创建automation、新仓库或开始RK3588。
已解释：视觉采集/驱动/推理/ROS2核心主体比较完整；完整Agent与M8交付尚未完成。

## 现场已收尾

- 自有板端测试均退出，最后仅原有edgevisiond服务；原服务未动。22:29已通知可正常关机后断电。
- M5/M7日志已下载核验；SSH helper 26078/82434均退出，凭据未入库。本机localhost8769预览也已停止。
- Windows XML_8h、Python Jetson大小写路径和utils是既有噪声，不暂存、不反转。
- 板端$HOME/jetson-inference-edgevision为固定父HEAD+SFTP源码，禁止pull/reset/clean；以source ZIP/hash为准。

## 代码与证据

- edgevision/v3.1已包含ef4f2f2正式M5对照、de91f03网页事实和03622eb M7部分工具链。
- 最后补交interview-checkpoint.md、这个暂停检查点及实际运行过的二元完成判定prompt实验。
- gh-pages 53402d9已推，在线HTTP200且新进度/数字匹配。HTML/资源/JS检查通过；CUA因kernel assets路径失败，未做新视觉复核，已completion_summary结束。
- progress.md为验收表；问题唯一正文debugging_journal.md，重点EV-EVIDENCE-003、EV-VLM-001/002/003。
- M5 evidence/2026-11-16-gpu-formal：五配置各3×300秒，646,305次完成，资源利用率/RSS/功耗对照待补。
- M7 evidence/2026-11-16-agent-checkpoint：121文件raw ZIP，SHA40d0e34e91237ef6eed9eafa55fdd368406c4ddee9b04e70f0b5b1722e900195。
- M7 R2源119文件SHA2b85768ef6acf9d2427e03a240d062c114d935bc837cbd16729a4d3a758050f7，精确Git blob比对后提交。

## M7真实状态

- R1 Windows CTest13/13；R2 target原生CTest15/15（非sanitizer）及Humble三包通过；R1旧检测真实GPU生命周期7项通过。
- build/m7-native-r1及build/install ros2-m7-r1目录复用构建R2，目录名不是源码身份。
- 实际node路径install/ros2-m7-r1/edgevision_ros/lib/edgevision_ros/edgevision_node。
- R4 snapshot→同帧detect→真实model plan→同帧VQA→resume均返回，context释放2次，最后exit0/物理shutdown确认。
- 总体Agent仍FAILED：中文短提示选了不必要的start_capture，被STATE_CONFLICT拒绝。先前英文重复get_status达到步数上限。
- R4系统MemAvailable最低158,412KiB，资源余量仍小，不是正式预算或干扰通过。
- 固定tests/agent_tasks_v1.json共22任务未正式整批跑，3完整轨迹、模型取消/超时/竞争、正式资源干扰待验。
- registered-tool-id-v2由真实模型选编号，host按schema造参数，zh-next-operation-v3为当前提示。不能用规则/预置计划冒充模型闭环。
- tools/vlm_planner_probe.py完成判定实验仅4/6且有过早完成，未接产品，不能当修复或正式任务成绩。

## 原 M 系列续做注意（2026-11-16）

- AgentTools/SnapshotStore/VlmProcess和Python Agent共享同一TaskManager/相机owner；最多6步，一活跃一待排、64保留记录；快照16张/32MiB raw+PNG预算。
- donor $HOME/edgeqwen只读；owned bridge build/vlm-native-r1/edgevision_vlm_bridge，SHA45c3f30351029b877339172ed19792fa6a9351219d8d402d28d37683969943e9。
- assets-r3保持original profile、排除不用的可选action；KV/input缩减被固定profile拒绝，不得跳过检查。
- Qwen3-VL-2B架构，cached engine完整导出谱系未重建；base权重/HF cache匹配不能证明engine来源，不继承旧性能。
- context释放仅限唯一CUDA owner销毁全部对象、前序物理完成后；绝不reset在途工作。
- 私有原始结果在父目录.tools及artifacts/2026-11-16，读保存JSON，别手抄PTY换行hash。

当时的续做计划保留如下，当前默认入口以上方的 J 系列说明为准。
Jetson优先修规划语义/资源拒绝边界，再跑22任务/三轨迹/取消竞争。另补M5资源、M6正式性能，
最后M8实时Web/RTSP、部署恢复及30min/2h/12h。静态网页不是实时控制台，组件长稳不是最终全栈长稳。
