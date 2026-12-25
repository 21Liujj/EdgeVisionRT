---
name: edgevision-roi
description: J03 / J04 旋转 ROI、裁剪和坐标逆映射。用于 EdgeVisionRT 机器人端侧视觉感知工程。
---

# J03 / J04 旋转 ROI、裁剪和坐标逆映射

[阶段入口](../../../projects/edgevision/docs/aerial-robotics.md) · [进度](../../../projects/edgevision/docs/aerial-progress.md) · perception-v2

定义原始图、校正图、letterbox、掌框、旋转裁剪、模型输出的变换链，保存每帧变换、镜像和有效区域。

先用已知四角、半像素、奇数填充、越界掌框、左右翻转和空区域测试往返，再对齐 CPU 与 CUDA。损失用原图像素和任务错误两层呈现。

ROI 复用需绑定手或实例 ID 及有效期。过期后再检测。用遮挡恢复序列比较漏检、抖动、额外延迟与错误重用。
