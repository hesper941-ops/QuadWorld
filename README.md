# QuadWorld

QuadWorld 研究固定控制策略下的四足机器人失稳预警。用 MuJoCo 采集 Unitree A1 的运动序列，比较树模型、LSTM 和闭环 RSSM 的风险排序、未来运动预测和实际可用预警时间。

**独立测试结果** · 冻结模型和报警配置后，在 800 条新采集的 A1 仿真轨迹上测试。[逐种子分类结果（CSV）](https://github.com/hesper941-ops/QuadWorld/blob/main/stage05e4/final/independent/results/classification.csv)列出了各模型的分类指标。

**阶段 01 至 05E.4 已通过人工验收，主体实验结束。** 独立匹配测试中，原始 RSSM 的 1 秒 AP 比直接 LSTM 高 0.0164，事件召回高 9.76 个百分点。短时监督降低了运动预测误差，三种结构改动均未稳定提高原始 RSSM 的 1 秒 AP。结果限于仿真，命中主要反映冲击后的快速识别。

| 使用场景 | 建议入口 |
| --- | --- |
| 课程答辩 | [研究问题、图表与实验边界](docs/研究复现索引.md) · [最终报告](stage05e4/final/05E4正式实验报告完整版.md) |
| 快速复核 | 克隆后从根目录运行 `python scripts/verify_archive.py`，Python 3.11 以上，仅需标准库。可核对划分、冻结证据、逐种子统计与报警结果 |
| 完整复现 | [资产与数据获取](docs/数据与复现.md) · [05E.3 训练](stage05e3/delivery/复现和验收索引.md) · [05E.4 复现步骤](stage05e4/复现说明.md) |

## 阶段 01 / 02 仿真与数据构建

- 阶段 01 验证了 50 Hz 控制、关节与动作对齐、外力冲击、低摩擦和执行器输出偏差。
- 阶段 02 已通过人工验收。冻结数据集含 5,000 条独立 A1 仿真轨迹、1,241,413 个控制步和 1,623 个独立失稳事件。正式数据采用自主仿真采集。 [阶段 02 验证记录](stage02/阶段02验证记录.md) · [D5RL 审查](stage01/D5RL_A1审查.md)

## 本地复现

采集环境在 Windows 上以 Python 3.13.5、MuJoCo 4.1.0 与 PyTorch 2.11.0 CPU 验证。以下命令从项目根目录运行。初次复现需先准备固定版本的 A1 场景与控制策略。 [资产获取与数据放置说明](docs/数据与复现.md)

```powershell
uv venv --python 3.13.5 .venv-cpu
uv pip install --python .venv-cpu/Scripts/python.exe --default-index https://pypi.org/simple --index-strategy unsafe-best-match -r requirements.txt

$qw = '.venv-cpu/Scripts/python.exe'
& $qw -m quadworld.pilot --config configs/stage01.json --out stage01-reproduction
& $qw -m quadworld.verify stage01-reproduction
```

使用新输出目录保留已有轨迹。绘图可使用单独的 [EDA 环境](requirements-eda.txt)。[采集环境的实测依赖清单](stage01/sources/environment.lock.txt)

## 阶段 02 数据归档

已知工况按 3,150 条训练、675 条验证、675 条测试冻结，500 条未知组合独立留作泛化测试。可在仓库中核对划分、事件、标签统计与训练集归一化参数。 [固定划分](stage02/dataset/splits.csv) · [数据字典](stage02/数据字典.md) · [工况统计](stage02/dataset/coverage.csv) · [交付复核](stage02/dataset/delivery_checks.json)

![阶段 02 各工况轨迹及失稳分布](stage02/dataset/eda/01_trajectory_outcomes.png)

[五张 EDA 图表和特征统计](stage02/dataset/eda) · [阶段 02 复现指南](stage02/复现指南.md)

## 阶段 03A 传统分类基线

已通过人工验收。基于 255 维统计特征，在冻结的常规测试集上，三个种子的 1.0 s 平均 AP 为 RF 0.5562、XGBoost 0.5811。未知组合分别为 0.2732、0.2575。验证集决定参数与阈值。原始轨迹和逐窗数组由获授权的交付渠道提供。

[验证记录与复现命令](stage03a/阶段03A验证记录.md) · [逐种子指标](stage03a/metrics_by_seed.csv) · [训练规模曲线](stage03a/figures/scale_validation.png) · [环境](requirements-baseline.txt)

## 阶段 03B 时序模型

三种子训练与复核完成。常规测试 1.0 s AP 为 LSTM 直接分类 0.6086、预测辅助分类 0.6108。未知组合分别为 0.2778、0.2675，两个模型沿用验证集阈值的窗口召回率均低于 1%。状态预测和分类使用各自的有效掩码。

[验证记录](stage03b/阶段03B验证记录.md) · [本地与单卡复现](docs/stage03b.md) · [学习曲线](stage03b/formal/learning.png) · [未知组合评分分布](stage03b/acceptance/risk_by_label.csv)

## 阶段 04A / 04B 闭环世界模型

RSSM 设计与本地验证已通过人工验收。以 25 帧历史编码确定性记忆和随机潜变量，按恒定指令推演 50 步，在第 10、25、50 步联合评价状态与风险。完整模型和两组消融已完成三种子 CPU 小样本验证。小验证集只有 10 个独立事件，不能据此判断正式模型排序。

[架构与损失](docs/rssm04.md) · [试跑和复核](stage04ab/阶段04AB验证记录.md) · [复现指南](docs/stage04.md) · [配置](configs/stage04.json)

## 阶段 04C RSSM 正式实验

04A 至 04C 已通过人工验收。完整模型与两项消融在 RTX 4090 上按三个种子各训练 20 轮。完整模型的 1 秒平均 AP 在常规测试为 0.6207，在未知组合为 0.2899。沿用验证集分类阈值时，未知组合窗口召回率仅 2.03%。事件预警采用独立的验证集误报预算，另行评价。

[验证记录](stage04c/阶段04C验证记录.md) · [单卡试跑](stage04c/阶段04C单卡试跑记录.md) · [复现与数据说明](stage04c/阶段04C复现指南.md) · [配对差值](stage04c/review/paired_ap.png) · [未来状态覆盖](stage04c/review/coverage.csv)

## 阶段 05 综合评价

阶段 05 已通过人工验收。按验证集每分钟 0.5 次误报预算，连续三个有效控制步达到阈值后报警。完整 RSSM 在常规测试与未知组合的平均事件召回率为 75.21% 和 2.13%。要求至少提前 100 ms 时，全体合格事件中的成功率为 55.28% 和 0.78%。共同命中的常规事件中，完整 RSSM 相对直接 LSTM 的提前量差值中位数三个种子均为 0 ms。

[验证记录与案例](stage05/阶段05验证记录.md) · [提前量补充](stage05/提前量补充.md) · [阈值](stage05/thresholds.csv) · [复现指南](stage05/阶段05复现指南.md) · [优化建议](stage05/阶段05优化建议.md)

## 阶段 05E.1 匹配诊断

已通过人工验收。50 组、200 条探索轨迹独立于 V1。在两种摩擦下都失稳的 17 组向下冲击中，完整 RSSM 在正常摩擦下三个种子分别命中 10、10、4 组，低摩擦下均未命中。冲击后 40 ms 的平均评分分别为 0.989 和 0.394。实际足端接触也随摩擦发生变化，结论限于本次匹配设计。

[试采与验证](stage05e1/阶段05E1验证记录.md) · [配对评分](stage05e1/common_scores.csv) · [分组指标](stage05e1/metrics_summary.csv) · [复现说明](stage05e1/复现指南.md) · [配置](configs/stage05e1.json)

## 阶段 05E.2 数据覆盖优化

已通过人工验收。V2 含 250 个匹配组、1,000 条轨迹和 244 次失稳，采集前按组固定为训练 150 组、验证 50 组和独立测试 50 组。低摩擦加冲击条件留出 10 种方向、摩擦档位与时长组合。沿用 V1 模型和原报警阈值，完整 RSSM 在 V2 验证集的事件召回率为 47.71%，低摩擦向下冲击的 23 次失稳均未命中。独立测试评分留在本地，未用于模型选择。

[验证报告与图表](stage05e2/阶段05E2验证记录.md) · [固定划分](stage05e2/dataset/splits.csv) · [验证集对照](stage05e2/baseline/validation/summary.csv) · [复现说明](stage05e2/复现指南.md) · [后续训练方案](stage05e2/增量训练方案.md)

## 阶段 05E.3 增量训练与报警对照

已通过人工验收。采用 V1 训练和 V1 加 V2 训练两个对照，固定三个种子。独立测试的 24 次低摩擦加冲击失稳中，完整 RSSM 三帧召回率由 15.3% 提升至 77.8%，提前至少 100 ms 的比例为 5.6%。分级报警分别达到 84.7% 和 16.7%，该子集每负分钟误报 0.896 次。有效命中主要反映冲击后的识别能力。

[正式报告](stage05e3/delivery/阶段05E3正式实验报告.md) · [复现索引](stage05e3/delivery/复现和验收索引.md) · [训练配置](configs/stage05e3.json) · [报警规则](configs/stage05e3_evaluation.json) · [冻结证据](stage05e3/joint.json)

## 阶段 05E.4 短时监督与独立消融

沿用增量训练 B 组 3,750 条训练轨迹和 875 条验证轨迹，复用 M0、M1 权重，新增三种结构各训练三个种子。冻结 15 个检查点和 60 套报警配置后，采集 200 个新匹配组、800 条轨迹、181 次失稳。下表按种子取均值，使用 1 秒风险连续三帧报警，时间以观测时钟计。提前达标比例以全部失稳事件作分母。

| 模型 | 1 秒 AP | 事件召回 | 提前 ≥100 ms | 误报/负分钟 |
| --- | ---: | ---: | ---: | ---: |
| M0 直接 LSTM | 0.3072 | 63.5% | 23.8% | 0.245 |
| M1 原始 RSSM | 0.3237 | 73.3% | 26.3% | 0.226 |
| M2 短时监督 | 0.3193 | 71.1% | 28.2% | 0.220 |
| M3 短时监督与推演融合 | 0.3175 | 70.9% | 28.2% | 0.271 |
| M4 短时监督与当前状态直连 | 0.3227 | 72.6% | 26.5% | 0.181 |

M2 在 20、60、100 ms 的标准化状态 RMSE 相对 M1 分别降低 25.7%、23.3%、18.1%。单独改变 M1 的报警规则，单时距分级确认将召回提高至 85.1%，误报增至 0.439 次/负分钟，其中一个种子超过验证时设定的 0.5 预算。扣除本机 CPU 计时的回放召回为 83.6%。

[设计与 CPU 试跑](stage05e4/design/阶段05E4设计与试跑.md) · [M4 等容量对照](stage05e4/ready/正式训练准备记录.md) · [联合冻结](stage05e4/final/joint.json) · [逐种子结果](stage05e4/final/independent/results/classification.csv) · [配对区间](stage05e4/final/independent/results/paired_ci.csv) · [延迟回放](stage05e4/final/timing/summary.csv)

![独立测试的模型配对差值与区间](stage05e4/final/figures/intervals.png)

## 项目结构与版本管理

| 路径 | 内容 |
| --- | --- |
| `quadworld/` | 仿真、扰动、标签、数据读取、训练、报警、统计与消融实现 |
| `configs/`、`requirements*.txt` | 冻结配置、分环境依赖与运行参数 |
| `scripts/` | 归档核验、单卡运行、结果收集、统计和报告生成入口 |
| `docs/` | 研究复现索引、数据获取、模型定义、资源与许可 |
| `stage01/`、`stage02/` | A1 冻结证据、V1 数据字典、划分、统计与 EDA |
| `stage03a/`、`stage03b/`、`stage04ab/`、`stage04c/` | 分类基线、时序模型及世界模型的设计与正式结果 |
| `stage05/`、`stage05e1/` 至 `stage05e3/` | 统一评价、匹配诊断、V2 数据扩充与 A/B 对照 |
| `stage05e4/{design,ready,final}/` | 短时监督设计、直连对照与正式独立测试的公开证据 |
| `assets/`、`outputs/` | 资产按固定来源补齐，运行目录仅在本地保存。公开统计目录与程序写入目录分开 |

大型数据、视频、模型权重和打包文件由原工程或已获授权的交付渠道管理。源码发布范围及第三方资源来源见 [第三方资源与授权](docs/第三方资源.md)。

仅使用 `main`，开发变更按阶段隔离，验收后经确认提交和推送。公开仓库创建、提交、推送、合并、打 Tag 与发布 Release 逐项确认。 [仓库操作规则](AGENTS.md)
