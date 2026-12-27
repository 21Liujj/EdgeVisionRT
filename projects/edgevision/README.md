# EdgeVisionRT · 机器人端侧视觉感知

[阶段总结与验收目标](docs/milestone-2026-12-27.md) · [复算业务结果](evidence/2026-12-27/README.md) · [端侧部署对照与 INT8 验收](docs/edge-deployment.md)

[全量视频回放、千问剪枝与跳检](docs/j13-flow.md) · [公开基线与限时任务命中](docs/business-baselines.md) · [原版 28 组 DROID 轨迹与 130 条指令](docs/j13-droid28.md)

**优先入口**　[光轮智能与 RoboReward 公开数据实验](docs/j13-public.md)。Jetson 使用公开机器人任务做算法实验，USB 相机用于采集、驱动和链路验证。

[J01–J15 当前进度](docs/aerial-progress.md) · [Jetson 离线全流程](docs/j14-replay.md) · [USB-CAN 与 RS-485 台架](docs/j06-workcell.md)

基于 Jetson Orin Nano 8GB 和单目 USB 摄像头，输出手物事件、同类物体身份和任务判断所需的视觉证据。

[系统分工与 2027 投递建议](docs/roadmap-2027.md) · [蓝瓶实拍回放](docs/j05-real-replay.md) · [F407 联调](docs/aerial-robot-comms.md) · [CAN 离线提案](docs/j06-can.md)

- 换电脑或开新 Codex 窗口，从 [接管提示词](docs/prompts/HANDOFF.md) 开始。
- 周末用 Jetson 和 STM32F407，按 [J02 和 J06-C0/C1 任务单](docs/prompts/Weekend_2026-12-26_27_J02-calibration-and-F407.md) 进行。
- 进度和实验边界见 [台账](docs/aerial-progress.md) 和 [J01–J15 路线](docs/aerial-roadmap.md)。
- 从仓库根目录构建和运行功能测试。

```bash
cmake -S projects/edgevision -B build/perception -DBUILD_TESTING=ON
cmake --build build/perception --parallel
ctest --test-dir build/perception --output-on-failure
```

板端完整推理需要已核对的上游 TensorRT 构建和对应模型。相机、推理依赖与历史证据入口见 [工作树、推理库与实验数据](docs/dependency-and-evidence.md)。个人代码只在此目录开发。
