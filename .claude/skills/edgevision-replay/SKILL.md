---
name: edgevision-replay
description: J01 双端回放、J11 操作切片与具身数据质检。用于 EdgeVisionRT 机器人端侧视觉感知工程。
---

# J01 双端回放、J11 操作切片与具身数据质检

[阶段入口](../../../projects/edgevision/docs/aerial-data.md) · [进度](../../../projects/edgevision/docs/aerial-progress.md) · perception-v2

J11 按[任务协议](../../../projects/edgevision/docs/aerial-task.md)保留片段边界、源帧与许可。核对曝光、模糊、手部出画、冻结、时间戳和丢帧。对照人工抽检报告边界偏差、检出与误剔。按原轨迹划分后再派生片段，人工复核前的模型描述不能当真值。

先建只读原图、清单、真值和预测四个边界。记录来源许可、场次、实例、时钟、尺寸、文件与解码 RGB 的 SHA256。空桌、单杯瓶、两同类和手遮挡均需列出覆盖数。人工注入和真实图分层。

校验输入大小、路径、去重、映射、序列和缺失标签。两端共享清单和规范化输入，比较从原图到张量、原始输出、阈值后结果的第一处偏差。样本缺失不能缩小分母。

标注与模型输出隔离。回放工具可仅依赖主机夹具，保存逐帧结果和汇总。验收覆盖损坏图、重复 ID、无标注、空检测、重排、哈希不符与非零失败退出。

J01 工具：`projects/edgevision/tools/j01_{dataset,host_reference,compare,stats}.py`，运行/离线脚本 `j01_*.sh`，CTest `j01_tools`。板端探针必须显式设 `LD_LIBRARY_PATH` 到修复版上游库（journal EV-J01-001）。张量探针要求 ≥20 张语料。
