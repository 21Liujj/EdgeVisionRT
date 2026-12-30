# EdgeVisionRT

**On-device visual perception for robots** · [Interactive demo](https://21liujj.github.io/EdgeVisionRT/) · [中文](README.md) · [Source](projects/edgevision/)

A gripper tips a dish toward two cups. Which cup did the instruction specify, and is the transfer visible? EdgeVisionRT connects detection, temporal evidence and vision-language scoring to make those questions inspectable.

[![Replay six sampled frames and compare detection precision](docs/assets/edgevision-preview.jpg)](https://21liujj.github.io/EdgeVisionRT/)

## System

| Platform | Role | Evidence |
|---|---|---|
| Jetson Orin Nano 8 GB | USB camera, CUDA, TensorRT and local Qwen3-VL inference | [Deployment](projects/edgevision/docs/edge-deployment.md) |
| RTX 5070 | Offline model experiments and controlled replay | [Host setup](projects/edgevision/docs/host-5070.md) |
| STM32F407 | Independent UART timing bench | [Startup experiment](projects/edgevision/docs/j06-reopen.md) |

The public demo runs on static records. Robot actions come from public recordings. Predictions do not drive actuators.

## Selected measurements

- [COCO val2017](projects/edgevision/docs/j01-coco-full.md) · Jetson FP16 YOLOv8n achieved 37.33% AP over 5,000 images. The first mixed INT8 build lost 2.59 AP points on a separate 168-image evaluation, so FP16 remains the baseline.
- [Small objects](projects/edgevision/docs/j04-union.md) · Conditional crops preserved the same proposals across 14 clips while reducing extra passes from 3,069 to 1,288. The crop stage took 57.06% less time over two runs.
- [Task progress](projects/edgevision/docs/j11-completion-audit.md) · The six-frame Jetson baseline recognized 0 of 21 completed tasks and reported zero false completions in 109 other tasks. Human review is still needed.
- [Clock alignment](projects/edgevision/docs/j06-reopen.md) · Median time from HELLO to first clock association after a host serial reopen fell from 2,086 to 453 ms over three runs per configuration. The MCU stayed powered.

## Run locally

~~~sh
cmake -S projects/edgevision -B build/perception -DBUILD_TESTING=ON
cmake --build build/perception --parallel 4
ctest --test-dir build/perception --output-on-failure
python3 -B showcase/build_results.py
python3 -m http.server 8000 --bind 127.0.0.1 --directory showcase
~~~

Open [localhost:8000](http://127.0.0.1:8000/). The default tests require no camera or model. The [earlier cascade](docs/legacy-cascade-en.md) has a separate build at the repository root. See [upstream notes](UPSTREAM.md), [dataset sources](projects/edgevision/docs/j13-public.md) and [license](LICENSE.md).
