# QuadWorld

QuadWorld 使用 MuJoCo 和固定的 Unitree A1 预训练控制策略，采集四足机器人在正常运动和扰动下的仿真轨迹，用于失稳事件标注及后续风险预测。

- 阶段 01 验证了 50 Hz 控制、关节与动作对齐、外力冲击、低摩擦和执行器输出偏差。
- 阶段 02 已在本地整理 5,000 条独立仿真轨迹和固定划分，等待人工验收。正式数据采用自主仿真采集，D5RL 审查留存于原工程。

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

## 工程约定

| 路径 | 内容 |
| --- | --- |
| `quadworld/` | CPU 仿真、扰动、标签和数据处理源码，具体入口随分支提供 |
| `configs/` | 经验证的运行参数及各阶段配置 |
| `assets/` | 本地机器人模型和预训练权重的放置目录 |
| `stage01/`、`stage02/` | 阶段证据和本地实验输出 |

大型数据、视频、模型权重和打包文件由原工程或已获授权的交付渠道管理。源码发布范围及第三方资源来源见 [第三方资源与授权](docs/第三方资源.md)。

`main` 保存已人工验收的稳定版本，`dev` 用于日常开发。公开仓库创建、提交、推送、合并、打 Tag 与发布 Release 逐项确认。 [仓库操作规则](AGENTS.md)
