# J07　从安装目录使用感知结果 SDK

已有 J05 `tracks.jsonl` 时，可以在独立 C++17 程序中解析每帧、检查时序并统计手与目标的观测次数。
[示例工程](../examples/perception_consumer/CMakeLists.txt)只使用安装后的头文件和库，无需 ROS、GPU、相机或上游源码。
接口范围见[感知结果契约](j07-result-contract.md)。本例只验证离线结果消费，不覆盖在线采集、订阅、取消或设备恢复。

## 构建与安装

从 `projects/edgevision` 目录执行，使用 CMake 3.16 以上版本、C++17 编译器和带 CMake 配置的
`nlohmann_json` 开发包（Ubuntu 的 `nlohmann-json3-dev`）。默认不安装 SDK。
打开 `EDGEVISION_INSTALL_PERCEPTION_SDK` 后，缺少该依赖会在配置时明确报错。

```bash
set -eu
run=$(mktemp -d)
echo "$run"
cmake -S . -B "$run/build" -DCMAKE_BUILD_TYPE=Release \
  -DEDGEVISION_INSTALL_PERCEPTION_SDK=ON -DBUILD_TESTING=ON
cmake --build "$run/build" --target test_perception_result -j2
(cd "$run/build" && ctest -R '^perception_result$' --output-on-failure)
cmake --install "$run/build" --prefix "$run/sdk" --component PerceptionSDK
find "$run/sdk" -type f
```

`test_perception_result` 会连带构建它使用的结果库。若只需安装，可用
`--target edgevision_perception_result` 构建并跳过测试。安装内容仅有结果库、
`include/edgevision/perception_result.h` 和 `EdgeVisionPerception` 的 CMake 配置与目标文件。

## 在独立目录运行示例

延续上面的 shell，把[示例](../examples/perception_consumer/main.cpp)和[两帧合成数据](../examples/perception_consumer/tracks.jsonl)一起复制到源码树外。

```bash
cp -R examples/perception_consumer "$run/client"
cmake -S "$run/client" -B "$run/out" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$run/sdk"
cmake --build "$run/out" -j2
(cd "$run/out" && ctest --output-on-failure)
"$run/out/perception_consumer" "$run/client/tracks.jsonl"
```

预期输出为 `{"frames":2,"hands":0,"objects":2,"visible":1}`。
同一个目标出现两帧计两次，其中一帧标记为可见。把最后一个参数换成 J05 实际运行的 `tracks.jsonl` 即可复查该次结果。

示例先调用 `ParsePerceptionResult`，再让同一个 `StreamGate` 逐帧检查时序。
全部通过后才输出统计并返回 0。空文件、格式错误、旧会话、代次回退、重复帧或时间倒退返回 1，
参数错误、输入文件无法打开或读取失败返回 2。示例的四个 CTest 分别检查正常统计、回退帧、缺字段和空文件。

## 接入自己的工程

```cmake
find_package(EdgeVisionPerception CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE EdgeVision::PerceptionResult)
```

源码中使用 `#include <edgevision/perception_result.h>`。目标会传递 C++17 要求与头文件路径。
静态库的 CMake 导出保留了私有链接依赖，因此安装配置会通过 `find_dependency` 查找 `nlohmann_json`。
若它也安装在自定义目录，配置消费者时传入 `-DCMAKE_PREFIX_PATH="$run/sdk;/path/to/json/prefix"`。

当前契约是草案，尚无跨版本二进制兼容承诺。部署时保留同一构建的头文件、库和 CMake 配置，
使用匹配的架构与 C++ 标准库 ABI。升级后重新编译消费者，用同一份样本和实际数据复查。
