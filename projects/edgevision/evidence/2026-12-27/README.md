# 2026-12-27 可复算实验摘录

运行 `python evidence/2026-12-27/flow/business.py` 可复算[同一模型请求预算下的任务正确数](../../docs/business-baselines.md)。flow 下的 every_frame-rail、adaptive-rail 与 power 为模块输入电源采样，不含设备标识。早期 5 段调度及轨迹摘要脚本的实测哈希保留当时版本，提交时清理了文件末尾的多余空行。

新增 [同批原视频检测、视觉剪枝、并发和动态调度](../../docs/j13-flow.md)。运行 `python evidence/2026-12-27/flow/verify.py` 从 [匿名逐任务记录](flow/paired.csv)、既有 ratings.csv 和逐帧时间复算。复算覆盖计数和分位数，无法从摘录重新推理或恢复原始 MCAP。

[全量 COCO 和 CUDA Graph](../../docs/j01-coco-full.md) · [PTQ 质量与层耗时](../../docs/j01-ptq.md) · [机器人任务关联](../../docs/j13-linked.md) · [虚拟串口启动对照](../../docs/j06-clock-start.md)。下方 recompute.py 专门核对任务评分、请求耗时和原串口样本。其他实验各有复算入口。

在 `projects/edgevision` 执行。默认仅用 Python 3 标准库，可选的分组重采样需要 NumPy。两条命令均不联网、不打开串口，也不依赖私有录像。

```bash
python evidence/2026-12-27/recompute.py
python evidence/2026-12-27/recompute.py --bootstrap
```

- [ratings.csv](ratings.csv) 源自 [teetone / RoboReward](https://huggingface.co/datasets/teetone/RoboReward/tree/469b9af76e8539e8d2ac553b081307738fd92ca5) 验证集的 [DROID](https://droid-dataset.github.io/) 部分，参考标注沿用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。按[采样流程](../../docs/j13-droid28.md)筛选并扩展同源条目，移除文本、视频及路径，加入三次板端预测。val_row 为原始验证文件从 0 起的行号，group 为源轨迹号，video_digest16 为视频 SHA-256 前 16 个十六进制字符，frames 为实际解码帧数，tail_gap 标记末帧之前的一次时间轴缺口。reference 保留原始等级。last、six、rubric 分别对应终帧、六帧和六帧加分级提示。UNKNOWN 表示拒答。
- [uart.csv](uart.csv) 为[同一次实板记录](../../docs/j06-hardware.md)中全部成功配对请求。每一代以首条成功请求的发出时刻为零点。round trip 包含主机排队，service 只计设备端服务区间。未配对请求无往返耗时，不填零。
- [service.csv](service.csv) 以 val_row 关联同一任务三种条件下的桥接层服务耗时。原始毫秒保留四位小数，转为整数后每单位 100 ns。计时不含排队、采集、传输与预热。300/350 ms 为事后敏感性分析，不是在线承诺。拒答计入按时返回，不计入按时答对。
- [measurements.json](measurements.json) 保存三张表的字节校验值、Jetson 运行摘要、实板分代统计和[合成台架](../../docs/j06-workcell.md)用例。IMU 状态计数、HELLO 到首次估计的间隔来自原始运行报告，无法从三张表独立重建。完整原始日志、模型和影像未公开。
- [recompute.py](recompute.py) 按共同作答行计算绝对误差的配对差。用 20261227 作种子，从 28 个源组等概率、有放回地抽 28 组，保留每组的全部派生行。每轮按有效行总数加权，忽略分母为零的轮次，取 10 万轮的 2.5% 和 97.5% 分位。该区间只描述本批样本。串口延迟采用 nearest rank 分位数。

[阶段总结与下一轮验收](../../docs/milestone-2026-12-27.md)
