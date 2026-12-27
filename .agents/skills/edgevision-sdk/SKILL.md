---
name: edgevision-sdk
description: 维护 J07 C++17 感知结果契约、安装包和独立消费者，排查 tracks.jsonl 拒收。
---

# J07 感知结果 SDK

在 `projects/edgevision/` 从 [结果契约](../../../projects/edgevision/docs/j07-result-contract.md) 查生产端 `tools/j05_pipeline.py`，解析入口为 `include/edgevision/perception_result.h` 和 `src/perception/perception_result.cc`。

- 缺失值保留 null，坐标用原图像素。验证字段完整性、边界、会话、代次和严格递增的帧号与时间。拒绝旧会话回流。J13 轨迹同名文件须先核对 schema。
- 按 [构建说明](../../../projects/edgevision/docs/j07-sdk.md) 用空目录、nlohmann_json、`EDGEVISION_INSTALL_PERCEPTION_SDK=ON` 和 `BUILD_TESTING=ON`。构建 `test_perception_result`，在构建目录运行 `ctest -R '^perception_result$' --output-on-failure`。
- 只安装 PerceptionSDK 组件，在独立目录从 `examples/perception_consumer/CMakeLists.txt` 链接安装产物。复核消费帧数、空观测和拒收样例，不靠源码树私有头文件。
- 已验证离线消费 480/480。在线订阅、慢读和取消转 `edgevision-ros2`，长稳转 `edgevision-delivery`。
