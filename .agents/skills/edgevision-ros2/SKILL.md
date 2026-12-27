---
name: edgevision-ros2
description: J07 ROS 2 Humble 接口、MCAP 读回、在线 QoS 与取消语义。
---

# ROS 2 与回放

以下路径和命令相对 `projects/edgevision/`。接口在 `ros2/edgevision_interfaces/`，节点在 `ros2/edgevision_ros/`，启动配置在 `ros2/edgevision_bringup/`，回放在 `ros2/edgevision_replay/`。保留固定上游子模块。

- 无 ROS 夹具用 `python3 -B ros2/edgevision_replay/test/test_replay.py`。MCAP 按 `docs/j07-ros-replay.md` 的 check、record、verify 逐项核对。
- `ros2/edgevision_replay/scripts/j07_replay.py` 使用独立回放命名空间和 is_replay。原实拍读回 497 条。J13 另用 `tools/j13_flow_bag.py` 读回 11,865 帧和 130 条决策，执行状态 UNKNOWN。
- 按 session、generation、frame_id 精确对帧。ROS header.frame_id 表示坐标系。保留源时间，注明跨片合成时轴，ROS 时间不能直接减单调时钟。
- 在线只走 ControlRouter，不另开相机。SetCapture 和 Action 显式传 generation，幂等重试保持原值。客户端禁用 ros-auto- 和 ros-boot- 前缀。区分受理、终态、取消和物理回收。
- 内部记录在物理完成后释放，外部 4096 条记录预算满则拒绝。额外 detection_image 必须与检测框同帧。
- 实测 QoS、慢订阅、有界队列和最长空窗。发布不阻塞采集，预览不持有 lease。区分采集失败、推理失败和空检测。
- 历史 M6 查 `docs/m6-ros2.md`。构建可仅对当前进程设 PYTHONNOUSERSITE=1，核对安装后实际加载的修复库，见 EV-ROS-002。注入节点和短窗结果单列。
- 离线读回不证明在线性能。完整 bag、私有图像留在受控目录。
