# D5RL A1 阶段 01 审查记录

**结论。D5RL A1 暂不进入本项目的数据或评价。** 2026-12-15 中国标准时间实测，官方列出的 Interpolate、Extrapolate Above 和 Hiking 压缩包均返回 HTTP 404 `NoSuchBucket`，同一桶的对象查询也返回 404。公开项目页和仓库指向同一发布位置，公开搜索未找到可验证的实际替代文件。本次审查完成了发布端点、论文、环境源码和读取逻辑的检查。实际数据行数、连续率、终止占比、观察列语义和再标注结果仍待获得原始文件后核验。[访问日志](sources/d5rl_access.json) · [官方发布说明](https://github.com/stanford-iris-lab/d5rl/tree/7ffae75b3db93032e9d6eb7b66acd89214f0bcbc#downloading-the-datasets) · [D5RL 论文](https://rlj.cs.umass.edu/2024/papers/RLJ_RLC_2024_305.pdf)

| 审查项 | 官方文档和源码能确认的内容 | 对 QuadWorld 的影响 |
| --- | --- | --- |
| 发布文件 | 三个 A1 ZIP。发布训练入口从对应目录的 `buffers/buffer.pkl` 取 `dataset_dict`，然后转换为离线 RL 训练所需结构。 | 同仓库 `benchmark/domains/d4rl2/envs/a1` 的旧 `a1-walk.hdf5` 接口属于另一入口。两者的字段和统计口径需要各自核实。 |
| 字段与观测 | 加载器依赖 `observations`、`actions`、`rewards`、`masks`、`dones`，并支持 `next_observations`。环境识别关节位置、速度、力矩，机身速度、陀螺、姿态及上一动作，并扁平化；Hiking 含导航目标信息。 | 已知接口未给出逐行的 QuadWorld 三维指令和原始策略动作一致性。论文的简化观测描述与源码观察项也要通过原数据列清单确认。 |
| 动作与控制策略 | 环境接收 12 个 PD 关节位置目标，带裁剪。论文说明速度数据由 0.5、0.8、1.0 m/s 三个目标的训练缓冲合并并重标奖励，包含从探索到成熟的行为。Hiking 使用方向条件策略。 | 数据策略与 QuadWorld 冻结的单一 A1 策略不同。已重标的目标速度和原始逐步三维控制命令语义不同。 |
| 采样频率与轨迹边界 | 注册环境的默认控制周期 0.05 s（20 Hz），物理步长 0.001 s。Interpolate、Extrapolate Above 注册上限为 400 步，Hiking 为 1,000 步。读取器使用 `dones` 分段，将 `masks == 0` 解释为 `terminals`，并复用 `dones` 作为内部 `timeouts`，转换时跳过某些尾步。 | 原始回放可能经过环形缓冲、合并和重标。需要核对逐条边界、有效容量和写入顺序、全字段长度、终点两侧 `next_observations[t]` 与 `observations[t+1]`，以及头尾残段。20 Hz 无法直接映射为本项目实际 50 Hz 的控制步。 |
| 终止与失稳标签 | SimpleRun 任务默认横滚或俯仰越过 60°时判任务失败，失败将折扣置零。Gym 最大步数是独立的时限。读取器提供的通用 RL 掩码无法描述触地、低高度、持续确认帧、系统异常等细粒度原因。 | 不能把 `done` 或 `mask == 0` 直接当成本项目物理边界事件。已知观测定义不足以确认 45°/高度 55% 的持续越界及躯干触地，也无法判断尾部短时越界。 |

源码审查固定在 `7ffae75b3db93032e9d6eb7b66acd89214f0bcbc`。 [发布缓冲加载与切分](https://github.com/stanford-iris-lab/d5rl/blob/7ffae75b3db93032e9d6eb7b66acd89214f0bcbc/examples/train_offline_a1.py) · [环境注册](https://github.com/stanford-iris-lab/d5rl/blob/7ffae75b3db93032e9d6eb7b66acd89214f0bcbc/benchmark/domains/a1/legged_mujoco/__init__.py) · [步长及终止逻辑](https://github.com/stanford-iris-lab/d5rl/blob/7ffae75b3db93032e9d6eb7b66acd89214f0bcbc/benchmark/domains/a1/legged_mujoco/tasks/run.py) · [A1 观测及动作](https://github.com/stanford-iris-lab/d5rl/blob/7ffae75b3db93032e9d6eb7b66acd89214f0bcbc/benchmark/domains/a1/legged_mujoco/robots/a1.py) · [环形缓冲](https://github.com/stanford-iris-lab/d5rl/blob/7ffae75b3db93032e9d6eb7b66acd89214f0bcbc/jaxrl2/data/replay_buffer.py)
