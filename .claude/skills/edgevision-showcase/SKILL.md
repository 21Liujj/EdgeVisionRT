---
name: edgevision-showcase
description: 维护 GitHub Pages 展示、公开证据转换和 J14 私有离线 HTML，防止混用数据。
---

# 展示与回放

- 仓库根的 `showcase/index.html`、`showcase/main.js`、`showcase/style.css` 为公开静态站。改图表前先核对指标、样本数和单位。模拟设备、录制结果和现场数据分开标记。页面不能请求个人设备或局域网服务。
- 在 `projects/edgevision/` 查看 `tools/showcase_data.py` 读取的已公开证据。需更新生成数据时运行 `python3 -B tools/showcase_data.py`，核对根目录 `showcase/data.js` 的差异，保留数据来源和素材授权。
- 从仓库根运行 `python3 -m http.server 8000 --bind 127.0.0.1 --directory showcase`，验证窄屏与桌面、切换样例、图层、空结果和相对路径。检查后停掉本次服务。提交 main 和 Pages 发布分别核验。
- 本机私有审阅用 `tools/j14_viewer.py`，见 [格式说明](../../../projects/edgevision/docs/j14-viewer.md)。它把整段视频嵌入 HTML，勿放入站点。离线执行 `python3 -B tests/test_j14_viewer.py`。屏幕协议转 `edgevision-display`。

12 月 30 日卡片单独用根目录 `python3 -B showcase/build_results.py` 校验，添加 `--write` 从已核对的 J04、J06、J14 汇总重建 `results.js`。检查 #continuity、#clearance、#reopen 的窄屏与键盘操作。gh-pages 仅发布静态文件，包含 results.js，排除 Python 脚本。

主机证据由 showcase/build_results.py 核对 J04 预算、三组评分、缓存预测和输入摘要。验证 #system、#host、六帧暂停与终帧检测切换。README 预览只取公开演示页面。
