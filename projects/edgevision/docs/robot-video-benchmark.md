# 机械臂操作视频评测协议

**待执行。** 本轮独立于 RoboReward 任务评分。先验证机械臂操作过程中，检测器能否找到正在操作的物体，跟踪器能否在遮挡后重新定位同一物体。

## 主线 · RoboInter-DROID

选 [RoboInter-Data](https://huggingface.co/datasets/InternRobotics/RoboInter-Data) 的 DROID 主相机视频。[字段说明](https://huggingface.co/datasets/InternRobotics/RoboInter-Data/blob/main/Annotation_with_action_lerobotv21/README.md)将 `annotation.object_box` 定义为被操作物体框，`annotation.gripper_box` 为夹爪框，均以左上角为原点。[标注工具](https://github.com/InternRobotics/RoboInter)采用 SAM2 辅助和人工复核。两种框各有质量等级，Primary 表示高置信，Secondary 可能有误。其余物体未必标全，不能直接当作全场景检测或多目标身份真值。

1. 固定版本、文件哈希、轨迹号和视角。排除与既有 DROID 样例同源的轨迹，无法核对的单列。按源轨迹划分开发集与留出集，同一次操作的不同视角和截短片段不得跨集。
2. 在查看预测前，分抓取前、接触、移动、放置和遮挡抽审。两人独立核对帧号、像素坐标、类别、可见性和连续身份，分歧复裁。按字段分别统计 Primary、Secondary 和缺失量。只在复核通过的 Primary 片段计主结果，缺标不作负样本。
3. 固定输入帧、阈值与后处理，仅替换 FP16 和混合精度引擎。分别报告杯、瓶目标在可见帧的同类框命中率（IoU ≥ 0.5），漏检计零。跟踪另给首帧框，在连续身份已核对的片段统计后续可见帧平均 IoU、遮挡结束后 5 帧内原 ID 恢复率。列出分母并按轨迹等权汇总。夹爪单列，不能用手框代替。

[许可说明](https://huggingface.co/datasets/InternRobotics/RoboInter-Data#license)要求回查原项目及源数据条款。使用前核对 [DROID](https://droid-dataset.github.io/) 与附加标注的授权范围，代码许可不能代替数据许可。

## 互补 · ARMBench

使用 [Amazon ARMBench](https://www.amazon.science/code-and-datasets/amazon-robotic-manipulation-benchmark-armbench) 真实仓储抓取图像中的物体和容器人工框、掩膜。按[论文表 I](https://cdn.amazon.science/16/f3/35fa6104443b86fd52d82640ec94/armbench-an-object-centric-benchmark-dataset-for-robotic-manipulation.pdf#page=4)复现 Mask R-CNN 分割基线，报告 mAP50、mAP75。另算框 AP 时与分割分表，无法还原原始划分时标明自定划分。这批静态标注不能验证轨迹身份。若另测 [RoboTrack-Bench](https://github.com/allenai/robotrack)，只报告点跟踪结果。
