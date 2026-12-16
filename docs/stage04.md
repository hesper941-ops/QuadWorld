# QuadWorld 04A / 04B 复现与单卡准备

[模型定义](rssm04.md) · [架构图](rssm04.svg) · [CPU 验证记录](../stage04ab/阶段04AB验证记录.md)

## 数据与环境

从项目根目录执行。前序实验基线为 22ce5f0。公开归档的 stage04ab 保存试跑记录，原始产物仍位于本地 outputs/stage04。解压本包至独立目录时已含必要的 03 模块及统计文件。补齐获授权的阶段 02 数据包，在 stage02/dataset 放置 trajectories/、targets.npz、splits.csv、config.json、delivery_checks.json、normalization.json 与 split_checks.json。沿用既有文件，禁止重生成划分。此阶段不依赖 MuJoCo 或预训练控制器。

本地实测 Python 3.13.5、torch 2.11.0+cpu、NumPy 2.1.3、SciPy 1.15.3、scikit-learn 1.6.1、Matplotlib 3.10.0、psutil 5.9.0、filelock 3.17.0。已有工程在 .venv-baseline 中通过 site.addsitedir 加载 .venv-cpu 的 torch。独立复现可在已装相应 CPU PyTorch 的环境执行以下命令。输出用新目录，保留原始验收目录。

```powershell
python -m pip install -r requirements-stage04.txt
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -m quadworld.verify04 --out outputs/repro04/checks.json
python -m quadworld.train04 smoke --device cpu --out outputs/repro04/cpu
python -m quadworld.audit04 --root outputs/repro04/cpu
python -m quadworld.budget04 --root outputs/repro04/cpu
```

verify04 读取全部训练与验证轨迹校验时间、哈希、抽样和掩码，梯度测试用 24 个真实窗口。smoke 按工况与事件分层轮取 60 / 30 条训练与验证轨迹，每个版本分别跑三个种子各 6 轮。audit04 仅用于这套固定 CPU 试跑，重放最佳检查点。budget04 按训练和验证批次数分别放大计时。smoke 与 pilot 不会触发正式训练。

## 04C 单卡候选流程

以下命令仅为后续人工验收后的运行准备，不属于 04A 和 04B 的试跑结果。使用已装 GPU 版 PyTorch 的单卡 Linux 环境，建议与 03B 一致的 Python 3.12、torch 2.8.0+cu128。CUDA 小批试跑只使用种子 2027，分层抽取 315 / 135 条训练与验证轨迹，三个版本各 1 轮。检查非有限值、实际显存、耗时、类别计数、输入与监督一致性。结果只用于确认资源和流程。

```bash
cd /root/autodl-tmp/QuadWorld
python -m venv --system-site-packages .venv-04
source .venv-04/bin/activate
python -m pip install -r requirements-stage04.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__,torch.cuda.get_device_name())"
python -m quadworld.train04 pilot --device cuda --out outputs/stage04/gpu-pilot
python -m quadworld.budget04 --root outputs/stage04/gpu-pilot
```

确认配置和预算后，保持相同设备、环境及源码。若修改候选参数，应使用新目录重新试跑。命令中的 --pilot 指向 GPU 试跑结果。正式训练核查试跑的环境、源码、配置、权重及验证文件哈希。训练结束写入 frozen.json。中断后用相同命令续跑，按每轮确定的随机种子恢复顺序和噪声。latest.pt 保存优化器与最近轮，best.pt 为最佳验证轮。进程锁防止重复启动。

```bash
python -u -m quadworld.train04 train --device cuda --pilot outputs/stage04/gpu-pilot --out outputs/stage04/formal
```

独立评价入口只在模型冻结且获准进行统一评价时使用。先核对训练记录和冻结摘要，再执行以下命令。

```bash
python -u -m quadworld.train04 evaluate --device cuda --out outputs/stage04/formal
```

- 数据加载复用 03B 的 Sequences，每条轨迹的归一化控制帧仅保存一份。用帧末索引按批获取 25×45 历史，按当前帧到最后完整控制帧的距离生成 50 步掩码。每批仅取第 10、25、50 步的 30 维真值。训练每 5 个有效锚点取 1 个，起点由轨迹 ID 的 SHA-256 前 4 字节小端值模 5 决定。验证和测试取完整有效分辨率。
- 正式配置候选为 2027、2028、2029，独立模型各 20 轮，批量 256，FP32，AdamW 学习率 0.001，权重衰减 0.0001，梯度裁剪范数 1。按验证 1 秒 AP 最大选模，并列保留较早轮。每个种子、版本和时距单独按验证 F1 最大选择分类阈值，并列取较高者。测试和未知组合不作调整。
- index.npz 包含轨迹及帧号、标签、分类和状态掩码。各版本 NPZ 保存逐窗 scores 与反归一化 predicted_state。PR 数组完整保存，图仅抽点。classification_by_seed.csv 含混淆计数，state_by_seed.csv 按物理单位报告 MAE、RMSE、覆盖率及窗口数。summary 表使用样本标准差。paired 表按相同种子计算完整模型减消融模型。事件预警的三步报警及误报预算在阶段 05 另行处理。
