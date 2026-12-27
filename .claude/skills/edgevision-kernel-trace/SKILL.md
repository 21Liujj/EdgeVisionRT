---
name: edgevision-kernel-trace
description: Jetson L4T、UVC 内核追踪、帧缺口归因与模块回退。
---

# UVC 追踪

以下路径相对 `projects/edgevision/`。J01 先查 `src/camera/v4l2_capture.cc` 的 DQBUF、sequence 和用户态丢弃计数。READY 淘汰或单次 EIO 不足以归因驱动。

- 需要驱动证据时读 `docs/m4-uvc-trace.md`。变更模块前按 `docs/m3-kernel.md` 核对实际 L4T、uname、配置、vermagic、Module.symvers 和运行模块的 sysfs GNU Build ID。
- `tools/fetch_kernel_sources.py` 冻结匹配源码，`tools/build_uvc_module.py` 构建原版。保留原模块、依赖、回退步骤并确认视频使用者已停止，禁止强载或擅改启动项与签名策略。
- 观测点见 `kernel/0001-uvc-frame-observability.patch` 和 `kernel/uvc_trace.h`。用 `tools/build_uvc_trace.py` 构建，`tools/uvc_trace_capture.py` 仅用独立 tracefs 实例，不清全局追踪。
- `tools/parse_uvc_trace.py` 按 USB 物理路径、stream ID、sequence、单调时刻关联消费记录，核对驱动时钟及来源。显式映射用户 generation，处理序号回绕，拒绝歧义和 trace 丢失。
- reason 0 为交给 vb2，1 为损坏帧内部回收，2 为停止或取消归还。与用户态池满、队列替换分开计数。
- 离线验证用 `python3 -B tests/test_uvc_trace_parser.py -v`。仅在实机专项使用 `tools/verify_uvc_trace.py` 比原版、补丁关闭和开启追踪三组，覆盖正常、慢消费、启停和真实拔插，异常也须恢复并核对 Build ID。
- 历史 M4 恢复记录关联 1803 条消费，内核流 1→2 对应用户代次 1→4。R1 有并行构建，R2 缺冻结频率记录，不能据此断言零开销。
- 历史回退后 taint 仍为 12288，恢复模块不清除标志。新环境重新取证，不据旧记录判断当前模块或自行重启。
