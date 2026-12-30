# FreqMind

[洁律 JieTune](https://github.com/RuSheng920/JieTune) 的独立训练模型与设备端运行时。Dueling Double DQN 使用 18 个输入和 30 种 CPU / GPU 组合。端侧通过温控约束执行推理与在线学习。

## 开发与发布

1. 使用 Python 3.11+ 安装 `pip install -r requirements.txt`。模型版本在 `VERSION`，使用 1.0、1.1 等稳定版本号。
2. 训练入口见 `python -m freqmind.train --help` 和 `freqmind/factored.py`。当前基准权重为 `freqmind/artifacts/policy_d3qn_seed0.npz`。先修改 VERSION，再用 `python -m freqmind.export` 更新策略与模型卡。
3. 如果修改了端侧源码，在 Git Bash 或 Linux 使用 Zig 0.13.0 运行 `bash freqforge/build-ai.sh`。提交导出文件和对应 ARM64 程序，推送到 main。
4. 使用已登录 GitHub CLI 的维护者账号运行 `python publish.py --publish`。脚本发布含策略、模型卡及运行程序的 FreqMind.zip 和校验清单，随后触发模块更新。仅运行 `python publish.py` 时生成本地包。
5. 如果云端工作流未启用，请把最新的 JieTune 主分支检出到本仓库的同级目录，发布脚本会自动调用它。

[下载正式版](https://github.com/RuSheng920/FreqMind/releases/latest) · [管理端](https://github.com/RuSheng920/JieTune-App)

模型组件包由模块打包程序使用。手机用户请安装完整模块。
