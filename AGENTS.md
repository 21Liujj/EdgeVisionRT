# EdgeVisionRT 开发入口

先确定任务属于哪套代码，按需读一个模块。用户当前目标优先。读开发说明不会启动板上服务。

- **Jetson + F407 机器人感知**在 `projects/edgevision/`。打开[模块索引](projects/edgevision/AGENTS.md)，根据任务读取 `.agents/skills/edgevision-<模块>/SKILL.md`，接着看它指定的代码和测试。接手进度用 `resume`。跨接口问题再补读相邻模块。RK3588 是另一工程。
- **原有常驻服务**在根目录 `apps/edgevisiond/`、`control_service/`、`src/`。仅改这套服务时查[运行契约](docs/legacy-daemon-contract.md)和[排障手册](docs/legacy-daemon-playbook.md)。其 stretch 坐标不能套用到机器人检测的 letterbox。
- **展示站**在 `showcase/`，入口为 [showcase 技能](.agents/skills/edgevision-showcase/SKILL.md)。

改前核对目标文件和工作区。保留未提交内容、子模块、设备端独立工作树和原始证据。只暂存本次明确修改的文件。凭据、模型、个人图像、原始视频和完整 bag 不入库。

技能正文在 `.agents/skills/`，`.claude/skills/` 逐文件镜像。增改模块时同步索引、技能和镜像，根目录执行 `python3 -B scripts/check_skills.py`。无需重复读镜像或把全部历史报告加载到上下文。
