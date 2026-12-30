# 机器人视觉感知工程

[演示](https://21liujj.github.io/EdgeVisionRT/) · [系统架构](docs/aerial-indoor.md) · [进度与验收](docs/aerial-progress.md) · [开发索引](AGENTS.md) · [主机实验](docs/host-5070.md)

从本目录进入 Jetson 与 F407 工程。先用冻结输入定位问题，再在目标硬件复测时延、功耗和异常恢复。

| 环节 | 实现 | 复现与验证 |
|---|---|---|
| 采集、缓冲和推理 | [src](src/) · [include](include/) · [kernel](kernel/) | [公开基线](docs/j01-coco-full.md) · [PTQ](docs/j01-ptq.md) |
| 物体定位和连续性 | [perception](perception/) · [J04 排序](tools/j04_host.py) | [候选与跳变](docs/j04-continuity.md) · [留出实验](docs/j04-host.md) |
| 多模态复核 | [板端桥接](apps/vlm_bridge.cpp) · [主机版](tools/j10_host.py) | [模型对照](docs/j10-host.md) · [完成漏判](docs/j11-completion-audit.md) |
| 输出与时序 | [ROS 2](ros2/) · [固件](firmware/) | [回放](docs/j14-replay.md) · [实板串口](docs/j06-reopen.md) |
| 测试与交付 | [tests](tests/) · [脚本](tools/) · [公开汇总](evidence/) | [公开展示](../../showcase/) · [依赖与原始证据](docs/dependency-and-evidence.md) |

## 运行基础测试

在本目录执行，使用独立构建目录。GPU 和实物验收另行运行。

~~~sh
cmake -S . -B ../../build/perception -DBUILD_TESTING=ON
cmake --build ../../build/perception --parallel 4
ctest --test-dir ../../build/perception --output-on-failure
~~~

[换机接管](docs/prompts/HANDOFF.md) · [阶段路线](docs/aerial-roadmap.md) · [实板交接](docs/home-2026-12-30.md) · [根目录历史服务](../../docs/legacy-cascade.md)
