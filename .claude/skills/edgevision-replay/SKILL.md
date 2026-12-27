---
name: edgevision-replay
description: J01 固定图双端复现、输入清单、张量差异与检测一致性核查。
---

# J01 固定输入复现

以下路径和命令相对 `projects/edgevision/`。

- `tools/j01_dataset.py` 管理输入，`tools/j01_host_reference.py` 跑主机参考，`tools/j01_compare.py` 定位差异，`tools/j01_stats.py` 复算时序。
- 最小夹具用 `python3 -B tests/test_j01_tools.py`。缺 NumPy 或 OpenCV 时退出 77 表示跳过。检查损坏图、重复 ID、漏项、重排、空检测和摘要不符。
- 原图只读，清单、真值和预测分开。记录许可、场次、尺寸、时间来源、文件及解码 RGB 的 SHA-256，按原始场次分组，保留完整分母。
- 双端固定同一清单，按解码、张量、原始输出、阈值及 NMS 定位首个偏差。确认实际 CPU/CUDA 执行，合成样例与真实样本分别报告。
- 5070 复测看 `docs/j01-host-retest.md`。旧 `tools/j01_run_host.sh` 打包成功可能掩盖失败，核对 CTest 与推理退出码。板侧探针通过 LD_LIBRARY_PATH 指向修复库（EV-J01-001），张量探针至少 20 张。
- COCO 全量见 `tools/j01_coco_full.py` 和 `docs/j01-coco-full.md`。FP16 在 5,000 张图上 bbox AP 为 37.33%。无标注视频仅评一致性，PTQ 校准集与验证集隔离。
- 公开机器人视频查 `edgevision-datasets`，动作切片、人工质检和任务判断查 `edgevision-task-eval`。
