# EdgeVisionRT

**机器人视觉感知与端侧推理**　[交互演示 ↗](https://21liujj.github.io/EdgeVisionRT/)　·　[English](README_EN.md)　·　[源码导航](projects/edgevision/)　·　[实验台账](projects/edgevision/docs/aerial-progress.md)

机器人把盘子里的东西倒进了指定的杯子吗？检测框只能告诉我们画面里有杯子。EdgeVisionRT 把目标位置、连续帧、自然语言指令和设备时间戳放在一起，检查每一步判断能否得到画面支持。

[![打开交互演示，逐帧查看机械臂操作并对比 FP16 与 INT8](docs/assets/edgevision-preview.jpg)](https://21liujj.github.io/EdgeVisionRT/)

## 用三分钟看一次实验

1. [切换推理精度](https://21liujj.github.io/EdgeVisionRT/#overview)。在 DROID 2196 的同一终帧，得分最高的杯子从 0.299 变为 0.235，跌破了 0.25 的显示阈值。
2. [核对任务](https://21liujj.github.io/EdgeVisionRT/#task)。指令指定右侧杯子。回看六帧，检查分数最高的框是否指向它，再比较模型评分与参考结果。
3. [追踪输出](https://21liujj.github.io/EdgeVisionRT/#device)。网页保留虚线候选，LCD 模拟器清除低分框。下面的串口时序实验另用真实 STM32F407 测量。

## 实验结论

| 问题 | 已测结果 | 验证范围 |
|---|---|---|
| [检测器能否复现公开精度？](projects/edgevision/docs/j01-coco-full.md) | YOLOv8n FP16 的 AP 为 **37.33%** | Jetson，COCO val2017 全部 5,000 张 |
| [量化后值得切换吗？](projects/edgevision/docs/j01-ptq.md) | 首版混合 INT8 引擎缩小 33.1%，GPU 计算慢 2.5%，AP 下降 2.59 个百分点。保留 FP16 | 固定输入计时，168 张留出图计分 |
| [每帧都需要补算小瓶吗？](projects/edgevision/docs/j04-union.md) | 裁剪补推 **3,069 → 1,288 次**，候选逐帧一致。补推环节耗时减少 57.06% | 14 段机器人视频，两轮均值。漏检仍存在 |
| [视觉语言模型能确认任务完成吗？](projects/edgevision/docs/j11-completion-audit.md) | 板端六帧基线正确识别 **0/21** 个完成任务，错报 0/109。保留人工复核 | RoboReward 的 DROID 子集，28 个源组，130 条指令 |
| [重开串口要多久才能对时？](projects/edgevision/docs/j06-reopen.md) | 首次时钟关联 **2,086 → 453 ms** | F407 持续供电，每组 3 次取中位数。起点为收到 HELLO |

## RTX 5070 的独立对照

[小物体留出集](projects/edgevision/docs/j04-host.md)上，同样增加 2,100 个候选，按分数选择命中 397 帧，学习排序只命中 344 帧。保留原配置。

[多模态实验](https://21liujj.github.io/EdgeVisionRT/#host)中，按图分组后复用视觉特征，每轮少做 53 次编码。130 次请求耗时合计的中位数下降 **12.48%**，六轮预测一致。原顺序只有两次相邻重复，收益限于离线批处理。

## 系统边界

| 位置 | 职责 | 入口 |
|---|---|---|
| RTX 5070 · 离线 | 固定数据版本、拟合候选排序、运行 Qwen 原权重和消融实验 | [主机复现](projects/edgevision/docs/host-5070.md) |
| Jetson Orin Nano 8GB · 端侧 | UVC 采集、TensorRT 推理、实例关联、语义复核和时序记录 | [架构](projects/edgevision/docs/aerial-indoor.md) · [推理代码](projects/edgevision/src/) |
| STM32F407 · 独立台架 | 串口对时、设备重连和协议验证 | [固件](projects/edgevision/firmware/) · [硬件记录](projects/edgevision/docs/home-2026-12-30.md) |
| 消费端 | 用 C++ SDK 或 ROS 2 获取结果，按帧回放证据 | [接口](projects/edgevision/include/) · [回放](projects/edgevision/docs/j14-replay.md) |

主线在 Jetson 本地运行，主机离线实验与板端测量分别记录。机器人动作来自公开数据回放。项目尚未控制真实机械臂，模型输出不会触发执行器。

## 本地运行

从仓库根目录执行。基础 C++ 测试无须摄像头和模型。GPU 推理、设备测试与数据评测单独配置。

~~~sh
cmake -S projects/edgevision -B build/perception -DBUILD_TESTING=ON
cmake --build build/perception --parallel 4
ctest --test-dir build/perception --output-on-failure
python3 -B showcase/build_results.py
python3 -m http.server 8000 --bind 127.0.0.1 --directory showcase
~~~

打开 [localhost:8000](http://127.0.0.1:8000/)。演示使用已发布的静态证据，离线打开 [showcase/index.html](showcase/index.html) 也可回放。

**继续开发**　[模块索引](projects/edgevision/AGENTS.md) · [依赖与数据](projects/edgevision/docs/dependency-and-evidence.md) · [任务分期](projects/edgevision/docs/aerial-roadmap.md) · [新窗口接管](projects/edgevision/docs/prompts/HANDOFF.md)

**历史与来源**　根目录的 apps、control_service 和 src 属于[早期三级级联服务](docs/legacy-cascade.md)。[板端快照](archive/board-snapshot/)单独归档。当前工程在 [projects/edgevision](projects/edgevision/)，公开站点在 [showcase](showcase/)。参阅[上游改动](UPSTREAM.md)、[许可](LICENSE.md)和[数据来源](projects/edgevision/docs/j13-public.md)。
