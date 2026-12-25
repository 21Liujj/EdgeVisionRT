# J01 晚间补测（2026-12-25 19:00 之后，需用户配合）

入口：`tools/j01_evening.py`。运行目录：`~/edgevision-evidence/perception/J01/J01-20261225-r2`（预检已 PASS，
18:16 复查仍 PASS，未打开相机）。
r1 的 16 张与结果原样保留；15:08/15:10 的空桌试拍在 `J01-20261225-r2-desk.*`，**不进**正式清单。

```bash
cd ~/jetson-inference-edgevision/projects/edgevision
T="python3 -B tools/j01_evening.py --run $HOME/edgevision-evidence/perception/J01/J01-20261225-r2"
```

## 摆放（每组 3 张，采完一组再换）

相机固定、斜向下、开灯，画面只有桌面，不拍人脸、证件、屏幕。依次：

| 组 | 摆放 | 三张之间 |
|---|---|---|
| empty | 桌上没有杯子、瓶子，可放笔、钥匙等 | 挪一下小物件 |
| single | 一个杯子或瓶子 | 换位置或朝向 |
| pair | 两个同类（两个杯子或两个瓶子） | 换间距或左右位置 |
| occlusion | 两个同类，手挡住其中一个的一部分 | 换遮挡程度 |

每组：用户说“摆好了”→ `$T capture <组名>`（3 秒后开拍，间隔 6 秒）→ AI 打开输出的 `review.jpg` 审核
（画面内容、亮度、是否有敏感内容）→ `$T accept <session_id>`，不合格则 `$T reject <session_id> --reason ...` 后重拍。

## 冻结与对比（不需要用户）

```bash
$T freeze     # 12 自采 + 原 12 COCO + 4 合成 = 28；校验原 16 张逐字节不变
$T trt        # 原张量探针（下限 20 不变）+ 板端 ORT CPU + 逐图对比
$T kit        # 生成 j01-host-kit-J01-20261225-r2.zip 并打印 5070 命令
$T usb 90     # 有目标的在线轮（保持 pair 布置），独立复算
```

5070（当前 VS Code 窗口只有 Jetson 终端，需在 5070 的 WSL 执行）：解开主机包后按
[j01-host-retest.md](j01-host-retest.md)（包内为 `HOST_RETEST.md`）逐步执行，末尾出现 `J01_HOST_PASS` 且
`exit=0` 才算通过。包内的 `run_host.sh` 在测试或推理失败时仍返回 0，**退出码 0 或生成了 `pc-out.zip` 都不代表通过**。
把返回的 `pc-out.zip` 放到运行目录，执行 `$T compare-pc <运行目录>/pc-out.zip`。它只检查 CPU/CUDA 推理状态，
主机 CTest 结果要另看 `host-ctest.log`。

自采图没有人工框标注，只用于双端一致性；TP/FP/FN 只在 COCO 12 张上计。
