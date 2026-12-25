# 工作树、推理库与实验数据

`21Liujj/EdgeVisionRT` 的 `main` 是机器人端侧感知应用的继续开发位置，源码在 `projects/edgevision`。迁移基于 `21Liujj/jetson-inference` 的 `b0a7aaf689f49eaaae157bb496c076a7555c9a44`。当前仓库根目录也保有原三级级联项目，两处有各自的 CMake 入口。

- 主机功能测试从 `cmake -S projects/edgevision -B build/perception` 开始。Linux 的相机功能测试启用 `-DEDGEVISION_ENABLE_V4L2=ON`。
- 跑 Jetson 的 C++ TensorRT 路径时，使用已验证的 Jetson 推理库，并显式提供 `-DEDGEVISION_ENABLE_V4L2=ON -DEDGEVISION_ENABLE_UPSTREAM_INFERENCE=ON -DEDGEVISION_UPSTREAM_PREFIX=<aarch64目录>`。该目录应含 `include/jetson-inference`、`lib`。板端原构建位于 `/home/nvidia/jetson-inference-edgevision/build-baseline/aarch64`，使用前核对库指纹。需要从头重建时，参考 [固定的推理依赖源码](https://github.com/21Liujj/jetson-inference/tree/b0a7aaf689f49eaaae157bb496c076a7555c9a44) 和 [构建与回退](baseline.md)。
- 板端 J01–J05 的原始证据在 `/home/nvidia/edgevision-evidence/perception`，模型与引擎留在设备上。引用历史 M 系列文件时使用 [固定历史证据](https://github.com/21Liujj/jetson-inference/tree/b0a7aaf689f49eaaae157bb496c076a7555c9a44/projects/edgevision/evidence)。
- 板端已有工作树继续供现场采集与核验。同步新仓库代码时使用独立检出，或逐文件检查和迁移。它的目录可能仍叫 `jetson-inference-edgevision`，以当前运行二进制和文件哈希判断版本。
