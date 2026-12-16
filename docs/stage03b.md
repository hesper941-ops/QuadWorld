# QuadWorld 阶段 03B 单卡实验

阶段 03A 已通过人工验收。03B 复用阶段 02 冻结轨迹与 03A 的训练锚点。主指标为 1.0 s AP。GPU 试跑后经确认，正式训练使用 3 个种子、3 个任务，每次 20 轮。正式结果见 [阶段验证记录](../stage03b/阶段03B验证记录.md)。

公开目录 stage03b 只含指标、图表及验证证据。完整复算需通过获授权渠道取得本地验收包。仅从 Git 检出时，先按[数据说明](数据与复现.md)补齐冻结数据和 run.jsonl，再从下方“数据与环境”开始。使用 Git 源码时跳过代码包解压和校验，安装依赖后先试跑。

## 在本地检查归档

在单独的空目录解压验收包。包内保留代码、训练结果和阶段 02 的索引与元数据。将既有冻结数据中的 5,000 个轨迹文件置于 stage02/dataset/trajectories 下。使用 requirements-stage03b.txt 指定的依赖，在解压根目录执行以下两条命令，无需 GPU。

```bash
python -m quadworld.audit03b --baseline outputs/stage03a
python -m quadworld.diagnose03b
```

第一条命令从原始轨迹和标签复算指标，并与 03A 的预测索引逐项核对。formal-files.sha256 中空的 .lock 是远端临时进程锁，不参与交付。第二条命令从 run.jsonl 读取扰动发生时间，仅在预测完成后统计。复算结果写入 outputs/stage03b/acceptance。复现实验请另用新目录，保留归档原件。以下安装步骤中，若使用已解压的验收包，可跳过代码包解压和对应的校验命令。

## 数据与环境

从工程根目录运行。已有 AutoDL 数据包解压到 /root/autodl-tmp/QuadWorld，包含 stage02/dataset 下的 trajectories、config.json、delivery_checks.json、split_checks.json、targets.npz、splits.csv 与 normalization.json。读取时校验冻结证据和已用轨迹的 SHA-256。入口依赖 Python 3.11–3.13 和 PyTorch 2.8 以上。CUDA 使用镜像预装的 GPU 版 PyTorch。CPU 小样本可使用 PyTorch 2.11 CPU 版。

在新实例上将代码包放到项目根目录后执行以下命令。已有环境时直接从试跑步骤继续。

```bash
cd /root/autodl-tmp/QuadWorld
tar -xzf QuadWorld-03B.tar.gz
sha256sum -c SHA256SUMS-03B.txt
python -m venv --system-site-packages .venv-03b
.venv-03b/bin/python -m pip install -r requirements-stage03b.txt
```

## 运行顺序

独立 CPU 检查从真实数据中取 60 条训练和 30 条验证轨迹，每个模型跑 2 轮。

```bash
python -m quadworld.train03b smoke --device cpu --out outputs/stage03b/cpu-smoke
```

GPU 小批试跑按工况和事件分层轮取 315 条训练、135 条验证轨迹，种子 2027，每个模型 1 轮。试跑样本的类别比例受分层抽取影响。核对 pilot_complete.json、epochs.csv 与 run.jsonl。峰值内存以进程启动以来的最大 RSS 计，显存列分别为每轮 PyTorch 分配峰值和保留峰值，单位为字节。总耗时含数据校验与结果落盘，单轮耗时分开列出训练和验证。

```bash
.venv-03b/bin/python -u -m quadworld.train03b pilot --device cuda --out outputs/stage03b/gpu-pilot
```

以下命令供用户确认正式训练预算后执行。采用相同环境和代码。调整配置后选新目录重新试跑。每个任务保存 latest.pt 和 best.pt，中断后重跑同一命令从最近完成的轮次继续。运行目录有进程锁。长任务可在 JupyterLab 终端执行或用 nohup 启动。

```bash
cd /root/autodl-tmp/QuadWorld
nohup .venv-03b/bin/python -u -m quadworld.train03b train --device cuda --pilot outputs/stage03b/gpu-pilot --out outputs/stage03b/formal >> outputs/stage03b/train.log 2>&1 < /dev/null &
tail -f outputs/stage03b/train.log
```

训练完成后检查 formal/frozen.json 与日志中的 complete，再运行统一评价。评价先复核权重、验证结果、代码与配置，沿用各模型、种子和时距的冻结阈值。已有完整结果时复核摘要。下载整个 outputs/stage03b 目录保留日志、权重和逐窗结果。

```bash
.venv-03b/bin/python -u -m quadworld.train03b evaluate --device cuda --out outputs/stage03b/formal
```

## 口径与文件

- 独立单层 LSTM 直接分类、三时距直接预测、预测辅助分类。最后一项把预测输出和历史表征拼接输入分类头，同时优化状态预测。窗口之间重置记忆。状态保持法将最后实测的 30 维状态复制到三个时距，确定性基准只计算一次。
- 输入按冻结训练集参数归一化，按批取同一轨迹截至当前的 25×45 历史。状态真值仅进入损失和评价。训练抽样使用轨迹 ID 的 SHA-256 前四字节小端整数模 5 作为相位。验证和评估使用每个有效锚点。小批结果仅用于检查流程。
- 每时距以实际训练有效样本的总数除以两倍对应类别样本数得到分类权重。分类损失按有效标签求均值，预测损失为有效目标上 30 维标准化 MSE。辅助分类使用两者加权和。分类任务按验证集 1.0 s AP 最大选择轮次，预测任务按验证集 MSE 最小选择轮次。并列保留最早轮次。阈值按验证集 F1 最大选择，并列取较高值。
- validation、test、unknown 中的 index.npz 由 episode_index 与 control_frame 定位。label_valid 用于分类，state_valid 用于预测。失稳提前终止会导致部分未来状态缺失，同一窗口上的有效分类监督仍可用。各预测文件行与索引一一对应，时距轴顺序为 0.2、0.5、1.0 s。scores 为未校准风险评分。predicted_state 为反归一化状态。hold.npz 只保存当前状态。
- classification_by_seed.csv 含窗口计数、AP、Precision、Recall、F1、阈值和混淆计数。无预测正例时 Precision 留空。state_by_seed.csv 按重力、角速度、关节位置和关节速度报告物理单位、覆盖率、样本量、MAE 和 RMSE。summary 文件含逐种子均值和样本标准差。PR 完整数组保存在各模型的 pr.npz，图中为抽点显示。learning.png 提供训练与验证曲线。
