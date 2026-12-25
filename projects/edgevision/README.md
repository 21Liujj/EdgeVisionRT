# EdgeVisionRT · 机器人端侧视觉感知

基于 Jetson Orin Nano 8GB 和单目 USB 摄像头，输出手物事件、同类物体身份和任务判断所需的视觉证据。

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
