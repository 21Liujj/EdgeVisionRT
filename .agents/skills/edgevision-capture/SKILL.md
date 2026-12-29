---
name: edgevision-capture
description: J01 USB 相机采集、V4L2 帧池、丢帧与拔插恢复。
---

# 采集与恢复

以下路径相对 `projects/edgevision/`。设备链路查 `src/camera/v4l2_capture.cc`，启停与重连查 `src/camera/v4l2_backend.cc`、`src/control_router.cc`。

- J13 公共机器人视频可直接离线评测。USB 只验证本机采集链路，换机位时仅需毫米坐标的任务才复核桌面映射。
- 唯一采集线程持有设备。先核对 by-id/by-path、能力与占用者，禁止另开预览。按协商的格式、步长、缓冲数及映射长度核算容量，拒绝未支持的多平面输入。
- DQBUF 后校验载荷，复制到预留槽并立即 QBUF。无槽也要归还驱动缓冲。单列 sequence 缺口、坏载荷、池满、READY 淘汰和停止丢弃。
- poll 同时监听 eventfd。停止发布后清队列、等 lease 归还，再 STREAMOFF、解除映射、关闭并确认 Stopped。其他线程不得抢关 fd。
- 仅稳定设备路径可自动恢复。由路由按错误类别有限退避，每次重开递增 generation，有效首帧后进入 RUNNING。重试预算跨重开累计，显式停止清除意图。
- Linux 构建启用 `-DEDGEVISION_ENABLE_V4L2=ON`。先在已构建目录执行 `ctest -R '^(capture_recovery|v4l2_capture|v4l2_backend)$' --output-on-failure`。
- 需实机复测时查 `tools/j01_usb_run.sh` 的参数和 `J01_UPSTREAM_LIB`，用新目录保存原始计数。采样另开一轮，由同一采集者有界复制并计开销。
- `docs/milestone-2026-12-27.md` 的 J01 短测为 640×360 YUYV，稳态 80 秒 2400 条，全程 READY 淘汰 66 帧、超时 1 次。历史 M2 R10 在途拔插见 `docs/m2-executor.md`，整机长稳另验。

[30 分钟 USB 预检](../../../projects/edgevision/docs/j01-preflight.md)用 `python3 -B tools/j01_preflight.py --run "$NEW" --seconds 1800 --out "$OUT"`。区分启动淘汰、稳态帧龄、相邻结果空窗和墙钟遥测缺测。保留原始分母及退出状态。

[模型缺失与重启](../../../projects/edgevision/docs/j01-preflight.md)只用新目录下不存在的模型参数引发错误。核对零发布、提交守恒、退出忙槽、相机释放和两次重启。按进程重启归档，物理重插另验。
