<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
    <img src="docs/assets/banner-light.svg" alt="FreqMind" width="100%">
  </picture>

  <p><strong><a href="https://github.com/RuSheng920/JieTune">洁律 JieTune</a> 的独立训练模型与设备端运行时</strong><br>Dueling Double DQN · 18 维状态输入 · 30 种 CPU / GPU 组合动作 · 端侧温控约束下推理与在线学习</p>

  <p>
    <a href="https://github.com/RuSheng920/FreqMind/releases/latest"><img src="https://img.shields.io/github/v/release/RuSheng920/FreqMind?style=flat-square&color=8b5cf6&label=Release" alt="Release"></a>
    <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
    <img src="https://img.shields.io/badge/Runtime-C99%20%C2%B7%20ARM64%20musl-06b6d4?style=flat-square" alt="C99 ARM64">
    <img src="https://img.shields.io/badge/Agent-D3QN-8b5cf6?style=flat-square" alt="D3QN">
    <img src="https://img.shields.io/badge/Params-3%2C231-0ea5e9?style=flat-square" alt="3231 params">
    <img src="https://img.shields.io/badge/License-PolyForm%20Strict%201.0.0-orange?style=flat-square" alt="License: PolyForm Strict 1.0.0">
  </p>

  <p>
    <a href="#-模型概览">模型概览</a> ·
    <a href="#-android-端侧自适应">Android 端侧自适应</a> ·
    <a href="#-安全层约束">安全层约束</a> ·
    <a href="#-目录与架构">目录与架构</a> ·
    <a href="#-开发与发布">开发与发布</a> ·
    <a href="#-测试与校验">测试与校验</a>
  </p>

  <p>
    <a href="https://github.com/RuSheng920/FreqMind/releases/latest"><b>⬇ 下载正式版</b></a> &nbsp;·&nbsp;
    <a href="https://github.com/RuSheng920/JieTune">洁律模块</a> &nbsp;·&nbsp;
    <a href="https://github.com/RuSheng920/JieTune-App">管理端 App</a>
  </p>
</div>

---

> [!NOTE]
> **给手机用户**：本仓库发布的是供 JieTune 模块打包程序使用的**模型组件包**（`FreqMind.zip`，含策略、模型卡与 ARM64 运行程序），不能单独刷入手机。手机用户请直接安装完整模块 **[JieTune](https://github.com/RuSheng920/JieTune/releases/latest)**。

## 🧠 模型概览

FreqMind 是一个可在设备端独立运行的强化学习调频策略网络：Python 侧负责仿真预训练、评估与导出；设备侧由 C99 程序 `freqmindd`（交叉编译为 `aarch64-linux-musl` 静态可执行文件）完成推理与在线学习，不依赖 Python 或大型推理框架。

| 项目 | 参数 |
| --- | --- |
| 算法 | **Dueling Double DQN**（`Q(s,a) = V(s) + A(s,a) − mean(A)`；在线网选动作、目标网估值） |
| 网络规模 | `18 → 1280 → 1280 → 1280 → (V, A)` 多层全连接，共 **3,343,391** 个参数；FP32 `model.bin` 约 **13.4MB** |
| 输入特征（18 维） | CPU/GPU 利用率与需求（含一阶差分）、余量 `headroom`、当前 `cpu_cap`/`gpu_cap`、CPU/GPU 温度、CPU/GPU 频率、`gpu_mem`、CPU/GPU 功耗、`bias` |
| 动作空间（30 种） | CPU 上限百分比 `{30, 45, 60, 75, 87, 100}`（6 档） × GPU 上限百分比 `{30, 50, 65, 82, 100}`（5 档） |
| 奖励构成 | 性能权重 `1.0`、能耗权重 `1.0`（功耗按频率 **2.5 次方**增长估算）、欠频损失 `0.4`、超温惩罚 `0.6`、调频抖动惩罚 `0.05`；端侧 `runtime.py` 通过 `reward.py` 的 `observed_reward` 按相邻两帧观测与实际执行上限计算奖励，与 `freqmindd` 保持一致 |
| 基准权重 | `freqmind/artifacts/policy_d3qn_seed0.npz`（由旧 D3QN 权重提升到三层 1280 宽共享干路，保持原 Q 输出作为冷启动基线） |
| 设备端在线学习 | 基准学习率 `2e-6`、折扣 `γ = 0.35`、基准探索率 `0.5%`。累计 16 条有效经验后每 4 条更新一次，每批 16 条。目标网络每 200 条入池样本同步。 |

### v1.4 手机负载反馈

FreqMind 在 JieTune 的有效模式为 `ai` 时给出 CPU/GPU 频率上限。默认每 3 秒决策一次，适合持续负载管理。内核继续负责线程调度和上限内的频率选择。白名单游戏默认进入 `turbo`，不会经过此策略。

- CPU 与 GPU 独立判断饱和。利用率达到 98% 时尝试增加上限，原上限低于 70% 时增加 25 个百分点，否则增加 10 个百分点。实际值仍受网络建议、温控、单步限幅和最高档约束。利用率在 80% 至 90% 时，压力较低的轴抑制不必要的升档。
- 从同一次 `/proc/stat` 读取 CPU 0–15 的计数差。最忙核心利用率达到 95% 时，CPU 上限至少给到 60%，回落到 80% 以下解除保护。这项反馈只影响端侧决策，18 维网络输入仍使用整机平均利用率。任一核心忙碌都可能触发，包括后台任务。
- 新增反馈仅在会话连续、CPU 或 SoC 温度有效、最高温低于 75°C、无低电量和系统繁忙保护且内存与 I/O 压力均低于 10 时生效。利用率缺失时保留该轴精确上限，温控优先。CPU/SoC 和 GPU 各取匹配温区中的最高有效值。
- v1.4 在利用率 65% 至低于 98% 且压力较低时增加防抖。降档时按 85% 目标利用率预留余量，最多提高原反馈下限 6 个百分点，且这项修正本身不会反向升档。利用率超过 90% 且未达 98% 时，用同一目标限制过大的升幅。满载响应、轻载回落和温控路径沿用 v1.3。
- [复测数据与方法](RELEASE_NOTES.md)涵盖稳态、突发和混合负载。基准权重、动作网格、训练超参和模块接口沿用 v1.2。

### 端侧训练与验证

- 学习需要连续的有效 CPU/GPU 利用率和 CPU 或 SoC 温度。缺少 GPU 温度时沿用 SoC 温度。传感器异常、切换前台、训练暂停及温控保护都会断开前后样本。利用率读不到的轴保留上次档位并继续经过温控。GPU 依次尝试 KGSL 与 GPU/Mali devfreq 的百分比负载节点。
- 以 CPU 需求 38%、GPU 需求 35% 分四类负载。每个应用各类单独统计。在当前负载类累计 32、256 条后，学习率和探索率降至基准值的 1/2、1/4。需求偏离该画像 25 个百分点时恢复基准值。探索只移动一个相邻档位，首帧、低电量或接近温控线时关闭。
- 近期 512 条按环形存储。被淘汰的经验按负载进入四个各 1024 条的长期队列。长期队列非空时，每批 12 条近期、4 条按场景抽样。每八次抽样有一次从两条候选中选 TD 误差较大的记录。回放池按槽位读写并检查损坏。饱和惩罚在 90% 至 98% 利用率间线性增加，梯度使用 Huber 损失。
- `live.bin` 保存在线网、目标网和 Adam 状态。首轮及每 50 次更新，在平均绝对 TD 误差低于 2 且最大权重偏移小于 0.01 时保存 `stable.bin`。非有限数、平均绝对 TD 误差超过 8 或最大权重偏移超过 0.02 会触发回退。数值保护无法判断用户体验是否改善。当前基准网络扩展为三层 1280 宽共享干路，旧网络输出保持一致，新增通道可由后续在线学习调整。
- `status` 的 `policy_diff / policy_checks` 只统计更新时同一输入下在线网与基础网的贪心动作差异，不包括探索和安全层。模型卡记录基准超参，`active_lr` 和 `active_eps_pct` 记录上次决策的设置。参数数量和 `live.bin` 体积固定。
- 旧版调参脚本 `tune.py` 为 Python 近似评估，仅模拟近期回放。检查长期池、画像、限温和暂停时以 C 运行时为准。

### 真机日志离线微调

从 v1.2 的 Log 版或已开启采集的普通版导出本地 `trace.log`，在本仓库执行以下命令。首条命令只在内存中验证，第二条可另存候选权重。

```powershell
python -m freqmind.trace trace.log
python -m freqmind.trace trace.log --candidate "$env:TEMP/freqmind-candidate.npz"
```

至少需要 80 条连续配对的有效经验。跳过跨应用、暂停、异常读数、计数跳跃或间隔过长的连接。按时间保留末尾约 20% 作验证，隔开一条过渡。仅当验证集相对固定目标的平均绝对 TD 误差下降且最大权重偏移不超过 0.01，才允许新建候选文件。不会覆盖基准、已有文件或自动上传。电池电压电流仅作放电功率统计，量纲依赖设备。仿真功率和饱和度仍是代理指标，不能从日志推断未执行动作的帧率、能耗或实际续航收益。

## 📱 Android 端侧自适应

在共享 D3QN 权重之上，端侧 C 程序还提供**按前台应用画像微调**与**设备压力感知暂停**，且不改变模型卡和 18 维输入格式：

### 按应用微调（`freqforge/src/adaptive.h`）

- **需求估计**：每个有效观测以利用率乘以「上次目标百分比」估算 CPU、GPU 实际需求，指数移动平均（EMA）的新样本权重为 **`1/8`**。每个部件至少需要 **4 个有效观测**后才开始独立微调。
- **微调步长与防抖**：以 **1 个百分点**为单位微调；平稳时抑制 1 个百分点的来回波动；回放到训练样本时动作会映射回最近的离散动作档，奖励按微调后的目标上限计算。
- **上下文连续性**：切换应用时保留设备温控计数，但丢弃跨应用的连续训练样本转换，避免把上一个应用的负载归因到下一个应用。

### 系统压力与电池保护（`freqforge/src/device_context.h`）

只读采集电池与系统 PSI 压力，**不参与写节点，仍由系统管理电池和温控**：

- 当内存 PSI 缺失时，用可用内存比例估算内存压力；其他未知/读取失败的读数不会触发对应保护规则。
- **默认暂停在线更新的触发条件**（满足其一即暂缓学习）：内存压力达到 **20** 或 I/O 压力达到 **20**、CPU 压力达到 **50**、电池温度达到 **42°C**，或**未充电且剩余电量不超过 5%**。
- CPU PSI 同时读取 `some avg10` 与单调递增的 `total`。相邻有效采样间隔在 0.5–63 秒时，按 `total` 增量换算短时排队占比，并取它与 `avg10` 的较大值参与原有 50% CPU 压力保护。计时回退、计数回退或间隔异常会把短时占比记为 `-1`，不改变平均压力的回退规则。
- `status` 在已有步骤时附带上次 CPU、GPU 温度和 `last_cpu_stall_pct`、`last_cpu_avg10`。缺失或不可比较的读数为 `-1`。状态文件末尾的 `cpu_psi` 与 `chip_temp` 字段向后兼容旧状态。

### 运行接口与环境变量

| 变量 / 接口 | 行为 |
| --- | --- |
| `FREQFORGE_APP` | 传入**有效包名**时启用该应用的独立记录；显式传入空值或非法值时**只推理不学习**；完全省略时保持与旧版守护进程兼容的**共享训练**模式 |
| `state/ai/profiles.bin` | 应用记录存储文件（位于模块目录下），使用包名的 **64 位散列**作为索引，最多保留 **256 个应用**（每个应用有 4 类负载画像），满时替换最久未更新的一项（散列可通过枚举已安装包名匹配回具体应用） |
| `FREQFORGE_HINTS=1` | 开启后，`freqmindd step` 在输出的 CPU、GPU 百分比之后**追加本轮建议延长轮询的秒数**（对应 `ai status` 的 `extra_delay`） |
| `FREQFORGE_TRAIN_TEMP_C` | 训练温控墙 40–120°C，默认 80°C。设为 `off` 时芯片温度与冷却不再暂停学习，电池与系统压力保护仍生效 |
| `FREQFORGE_SOFT_C` / `FREQFORGE_HARD_C` | 软限频 40–120°C、硬降档 41–120°C。软阈值须低于硬阈值，两者同为 120°C 时硬降档优先。固定模式使用自定义值，AI 模式取自定义值与模型保护阈值中的较低值 |
| `FREQFORGE_BATTERY_C` / `FREQFORGE_ASSIST_C` | 电池保护 30–120°C，调高会延迟保护。AI 负载反馈与探索截止 35–120°C，最迟在实际软限频时触发 |
| `freqmindd thermal` | 固定模式只读温区和电池，输出 `级别:连续过热次数:剩余冷却步数`，不加载模型、不写训练状态 |
| `FREQFORGE_THERMAL_STATE` | 守护进程在自定义温控下跨模式传入 `连续过热次数:剩余冷却步数`，首次可为空。配合 `FREQFORGE_HINTS=1` 时，`step` 在延长秒数之后、调试字段之前追加与 `thermal` 相同的单个字段 |

`freqmindd status` 用 `thermal_supported=1` 标记接口支持。运行时设置不改动模型卡或导出的策略。芯片温度取最高有效读数，缺失温度的模型输入占位值不会触发温控墙。

电池温度优先使用 AaTempSpoof 的 `/dev/aatempspoof/real_batt_temp` 缓存，单位为 0.1°C。仅接受最近 180 秒内更新的有效整数。缓存不存在、过期、时间在未来或内容无效时读取 `/sys/class/power_supply/battery/temp`。AI 决策、训练保护和固定模式的 `thermal` 命令共用此规则。`status` 输出 `battery_temp_source=aatempspoof|system|unavailable` 和有效时的 `battery_temp_decic`。例如 `304` 表示 30.4°C。运行时只读取温度，不改写任何温度源。

CPU 与 GPU 分别排除 `trip` 阈值节点、电池节点和 `socd`。部分设备将仍会更新的芯片温区标为 `disabled`，对应一侧无其他有效温区时保留这些读数。GPU 频率比例以硬件频表峰值为分母，兼容 KGSL 的 MHz、Hz 频表和 GPU/Mali devfreq。缺少确定的频表时使用中性占位值。

## 🛡 安全层约束

强化学习输出**永远不直接裸写频率**——Python `safety.py` 与端侧 C 代码 `freqmindd.c` 的 `shield_apply` 保持语义一致的安全屏蔽层：

| 触发条件 | 强制动作 |
| --- | --- |
| 温度 `>= 92°C`（硬阈值） | **立即强制最低档**，不受单步限幅拖延 |
| 连续 3 步触发硬阈值 | 进入 **10 步硬冷却** |
| 温度 `>= 80°C`（软阈值） | 限制软上限：**CPU ≤ 75% / GPU ≤ 70%** |
| 任意时刻下限保护 | **CPU / GPU 均不低于 25%** |
| 非紧急常规调节 | 单步升降限幅 **±60%**，抑制频率抖动 |

模型卡 `freqforge/ai/model.json` 遵循 `freqmind-model-card v1` 规范，记录 `model_version`（恒等于 `v<VERSION>`）、网络结构、动作网格、训练超参、端侧在线参数，以及源 `policy_d3qn_seed0.npz` 与导出 `policy.txt` 的字节数和 **SHA-256**；模块加载时会进行校验。

## 📁 目录与架构

```mermaid
flowchart LR
    subgraph HOST["训练与导出侧 · Python 3.11+ (freqmind/)"]
        SIM["sim.py 仿真环境<br/>telemetry.py 遥测"]
        AGENT["agent.py / factored.py<br/>D3QN 或 CPU/GPU 分路预训练合并"]
        SAFE1["safety.py 安全层"]
        EXP["export.py 导出<br/>artifacts.py 模型卡与校验"]
        NPZ["artifacts/policy_d3qn_seed0.npz"]
        SIM --> AGENT
        AGENT --> SAFE1
        AGENT --> NPZ
        NPZ --> EXP
    end
    subgraph DEV["设备端 · ARM64 (freqforge/src/)"]
        ADP["adaptive.h 应用画像微调<br/>device_context.h 压力与电池保护"]
        BIN["freqmindd.c 主运行时<br/>→ bin/freqmindd (C99 静态编译)"]
        SAFE2["shield_apply 温控安全屏蔽"]
        ADP --> BIN
        BIN --> SAFE2
    end
    POL["ai/policy.txt · ai/model.bin · ai/model.json"]
    JIETUNE["JieTune 模块 lib/ai.sh<br/>传入 FREQFORGE_APP · 应用簇形状与上限"]
    EXP --> POL
    POL --> JIETUNE
    JIETUNE --> BIN
    SAFE2 --> JIETUNE
```

<details>
<summary><b>📂 完整目录结构（点击展开）</b></summary>

```text
├── freqmind/                  # Python 训练 / 仿真 / 导出包（依赖仅 numpy、psutil）
│   ├── config.py              # 动作网格、D3QN 超参、安全阈值、奖励权重、设备端在线参数
│   ├── features.py            # 18 维特征构造
│   ├── model.py / agent.py    # Dueling Double DQN 网络与智能体
│   ├── factored.py            # CPU / GPU 分路预训练并合并价值函数
│   ├── sim.py / telemetry.py  # 仿真负载/温度/功耗模型与主机遥测
│   ├── safety.py              # 温控与限幅安全层（与 C 端语义一致）
│   ├── reward.py              # 端侧观测奖励函数（与 freqmindd 对齐）
│   ├── runtime.py             # 主机侧推理/在线运行（默认 dry-run，支持 --benchmark）
│   ├── export.py              # NPZ 权重 → policy.txt + FP32 二进制 model.bin
│   ├── artifacts.py           # 模型卡生成、默认权重解析与 --verify 只读校验
│   ├── train.py / tune.py     # 训练与参数整定入口
│   ├── artifacts/             # 基准权重 policy_d3qn_seed0.npz 与指标
│   └── tests/                 # Python 单元测试
└── freqforge/                 # 端侧交付物
    ├── src/freqmindd.c        # C99 主文件：推理 + 在线学习 + shield_apply
    ├── src/adaptive.h         # 按前台应用估算需求与微调画像
    ├── src/device_context.h   # 只读电池温度与系统 PSI / 内存压力检测
    ├── bin/freqmindd          # 已跟踪的 ARM64 musl 静态可执行程序
    ├── ai/policy.txt          # 导出的兼容文本策略（只由 export 生成）
    ├── ai/model.bin           # 设备端优先加载的 FP32 二进制模型（只由 export 生成）
    ├── ai/model.json          # 模型卡、架构与 SHA-256（只由 export/artifacts 生成）
    ├── build-ai.sh            # Zig 0.13.0 交叉编译脚本（自动定位 Python 包 ziglang）
    └── tests/                 # C 自测、设备上下文与在线训练对齐测试
```

</details>

## 🛠 开发与发布

> [!TIP]
> 手机端最终使用的是完整模块 `JieTune`，FreqMind 的 `VERSION`（格式 `1.0`、`1.1` 等稳定号）决定模型组件版本 `model_version`（`v<VERSION>`）。

### 1. 准备环境

使用 **Python 3.11+** 安装依赖：

```powershell
pip install -r requirements.txt
```

### 2. 训练与导出策略

- 训练入口与参数说明：`python -m freqmind.train --help`（支持 `--algo d3qn|dqn`、`--factored` 分路预训练合并、`--steps`、`--seed`、`--export` 等），分路合并逻辑见 `freqmind/factored.py`。
- 当前基准权重为 `freqmind/artifacts/policy_d3qn_seed0.npz`。
- **标准改版本流程**：先修改 `VERSION`，再运行导出命令更新 `policy.txt`、`model.bin` 与 `model.json`，保证 `model_version` 与 SHA-256 一致：

  ```powershell
  # 例如训练并导出（注意 --export 会写出策略文件，请勿随意覆盖基准）
  python -m freqmind.train --algo d3qn --steps 60000 --seed 0 --export

  # 修改权重或 VERSION 后，从基准 NPZ 重新导出 policy.txt、model.bin 与 model.json
  python -m freqmind.export
  ```

### 3. 编译设备端程序（修改 C 源码时）

如果修改了 `freqforge/src/freqmindd.c`、`adaptive.h` 等端侧源码，在 **Git Bash 或 Linux** 使用 **Zig 0.13.0** 交叉编译（脚本会自动从已安装的 Python 包 `ziglang` 0.13.0 找到编译器，无需 PATH 中有 gcc/clang），随后提交导出文件、对应 ARM64 程序并推送到 `main`：

```sh
sh freqforge/build-ai.sh
```

### 4. 发布正式组件包

只维护 `main` 分支。推送 `main` 且改动 `VERSION`、`freqforge/**`、`freqmind/**` 或 `publish.py` 时，`.github/workflows/release.yml` 会自动编译 ARM64 运行时、跑单元测试与模型卡校验；若 `VERSION` 对应的 tag 尚未发布，工作流会自动调用 `publish.py --publish` 创建正式 Release 并上传 `FreqMind.zip` 与 `manifest.json`（已存在同名 Release 时幂等跳过）。也可在 GitHub Actions 页面手动运行 `Release FreqMind`。

本地维护者也可使用已登录 GitHub CLI（`gh`）的维护者账号在干净的 `main`（已推送至远端）运行：

```powershell
# 正式发布 FreqMind.zip（含策略、模型卡及 freqmindd 运行程序）与校验清单，随后触发模块更新
python publish.py --publish

# 仅运行不带 --publish 的命令：只在本地生成 dist/ 下的包，不发布 Release
python publish.py
```

- 发布后模块仓 `JieTune` 会自动感知新的正式模型 Release 并联动打包（每 15 分钟轮询兜底）。模块每次发版同时提供正式包与 `-log.zip` 采集包。
- 发布前会强校验模型卡 `model_version` 以及 `policy.txt` / 源 NPZ 的 SHA-256；请勿覆盖既有 tag 或 Release 附件。

## ✅ 测试与校验

```powershell
# 只读校验模型卡与 policy.txt 哈希（不改写文件）
python -m freqmind.artifacts --verify

# 定向单元测试（使用点分模块路径）
python -m unittest freqmind.tests.test_artifacts
python -m unittest freqmind.tests.test_freqmind
python -m unittest freqmind.tests.test_factored.FactoredTest.test_export_matches_checkpoint
```

> [!WARNING]
> 全量测试中的已知例外：`freqmind/tests/test_factored.py` 的 `test_new_and_old_policy_grid` 硬编码读取未入库的历史文件 `freqmind/artifacts/policy_v170.npz`，在本仓库全新检出下会报文件缺失，其余用例均可单独点分运行通过。请勿为了跑通它把大文件随意拷入仓库。

---

## 📄 许可证

本仓库采用 **[PolyForm Strict License 1.0.0](LICENSE)**（源码可见 / Source-Available，**非 OSI 定义的开源协议**）。适用范围包括全部原创 Python / C 源码、构建与发布脚本、模型权重与 `.npz` 检查点、`policy.txt`、模型卡 `model.json`、文档，以及正式发布的 `freqmindd`、`FreqMind.zip` 等二进制产物。

- **允许**：个人及非商业目的下载、阅读、运行未修改的软件（含配合官方未修改 JieTune 模块刷入使用）；非商业原样分享未修改的仓库或官方 `FreqMind.zip`；将官方原版模型文件**作为未修改官方 JieTune 模块包（`JieTune_v*.zip` 等）的组成部分**原样随附转发。
- **禁止（未经作者事先书面许可）**：修改代码或模型后制作衍生版本（含私自微调/重训练后发布修改版权重）、修改 `freqmindd` 或策略文件、将模型文件或程序拆出来单独分发、放进非官方魔改包二次分发、任何商业使用。
- 通过模块自身配置接口修改运行参数不属于修改本软件。如需商业使用、二改或单独分发授权，请联系作者 [@RuSheng920](https://github.com/RuSheng920)。
- NumPy、psutil、Python 等第三方依赖按各自原许可证授权，不受本许可证限制。

> 本段中文说明仅供参考，正式条款以 [LICENSE](LICENSE) 中的英文文本为准。

---

<div align="center">
  <sub>作者：<a href="https://github.com/RuSheng920">凡世如笙</a> · 服务于 <a href="https://github.com/RuSheng920/JieTune">JieTune · 洁律</a></sub><br>
  <sub><a href="https://github.com/RuSheng920/JieTune">JieTune 模块</a> · <a href="https://github.com/RuSheng920/JieTune-App">JieTune-App 管理端</a> · <a href="https://github.com/RuSheng920/FreqMind">FreqMind 模型</a></sub>
</div>
