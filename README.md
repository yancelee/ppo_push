# PPO Push

本项目使用 Stable-Baselines3 的 PPO 算法，在 MuJoCo 中训练 Franka Panda 机械臂完成 Push 推物任务。项目包含自定义的 `panda_mujoco_gym` 环境、PPO 训练脚本、模型评估脚本、训练过程 GIF 以及已保存的模型文件。

## 项目功能

- 基于 Gymnasium / Gymnasium Robotics 注册 Franka Panda 机械臂任务环境。
- 支持 `Push`、`Slide`、`PickAndPlace` 三类任务，每类任务包含 `Sparse` 和 `Dense` 两种奖励形式。
- 默认训练环境为 `FrankaPushSparse-v0`。
- 训练时自动保存 PPO 模型、TensorBoard 日志和定期评估 GIF。
- 测试脚本支持指定模型路径、评估回合数、渲染窗口和导出测试 GIF。

## 目录结构

```text
.
├── ppo_push/
│   ├── train/
│   │   └── train1.py                 # PPO 训练入口
│   ├── test/
│   │   └── test_push_model.py         # 训练模型评估入口
│   └── panda_mujoco_gym/
│       ├── __init__.py                # Gymnasium 环境注册
│       ├── envs/                      # Franka 任务环境实现
│       └── assets/                    # MuJoCo XML、机械臂网格资源
├── model/
│   └── PPO_push_with_gif.zip          # 已训练 PPO 模型
├── gifs/                              # 训练过程中保存的推物效果 GIF
├── tb_logs/                           # TensorBoard 日志
├── PPO_2.csv                          # TensorBoard 导出的平均回合长度曲线
├── PPO_2 (1).csv                      # TensorBoard 导出的平均回合奖励曲线
├── PPO_2 (2).csv                      # TensorBoard 导出的成功率曲线
└── ppo_push_train_with_gif_time.txt   # 训练耗时记录
```

## 环境与依赖

建议使用 Python 虚拟环境运行项目。代码中用到的主要依赖包括：

- `gymnasium`
- `gymnasium-robotics`
- `mujoco`
- `stable-baselines3`
- `torch`
- `numpy`
- `imageio`
- `tensorboard`


## 训练模型

在项目根目录运行：

```bash
python ppo_push/train/train1.py
```

训练脚本默认配置：

- 环境：`FrankaPushSparse-v0`
- 总训练步数：`1_800_000`
- 最大单回合步数：`100`
- PPO 策略：`MultiInputPolicy`
- 模型输出：`model/PPO_push_with_gif.zip`
- GIF 输出：`gifs/Push_Sparse_*.gif`
- TensorBoard 日志：`tb_logs/`
- 训练耗时：`ppo_push_train_with_gif_time.txt`

训练脚本支持通过环境变量调整部分参数：

```bash
SB3_NUM_ENVS=4 MAX_EPISODE_STEPS=100 PPO_N_STEPS=1024 PPO_BATCH_SIZE=256 SB3_DEVICE=auto python ppo_push/train/train1.py
```

可用环境变量：

- `SB3_NUM_ENVS`：并行环境数量，默认根据 CPU 核心数取最多 8 个。
- `MAX_EPISODE_STEPS`：每个 episode 的最大步数，默认 `100`。
- `PPO_N_STEPS`：PPO 每轮采样步数，默认 `1024`。
- `PPO_BATCH_SIZE`：PPO batch size，默认 `256`。
- `SB3_DEVICE`：训练设备，可选 `auto`、`cuda`、`cpu`。

查看 TensorBoard：

```bash
tensorboard --logdir tb_logs
```

## CSV 训练曲线分析

根目录下的 3 个 CSV 文件是从 TensorBoard 训练日志中导出的标量曲线，列格式均为：

```text
Wall time,Step,Value
```

这 3 份文件都包含 159 个数据点，记录范围从 `8,192` step 到 `1,302,528` step。结合本项目的稀疏奖励机制，可以按如下方式理解：

| 文件 | 指标含义 | 起始值 | 末尾值 | 最优值 | 后 10 个点均值 |
| --- | --- | ---: | ---: | ---: | ---: |
| `PPO_2.csv` | 平均回合长度，越低通常表示越快完成任务 | `88.13` | `48.51` | `48.51` | `57.00` |
| `PPO_2 (1).csv` | 平均回合奖励，稀疏奖励下越接近 0 越好 | `-88.01` | `-47.76` | `-47.76` | `-56.34` |
| `PPO_2 (2).csv` | 成功率，越高越好 | `0.12` | `0.75` | `0.75` | `0.66` |

从曲线数据看，训练早期策略表现不稳定：在 `221,184` step 附近，平均回合长度达到 `97.03`，平均奖励降到 `-97.00`，成功率也降到最低约 `0.03`。这说明该阶段智能体大多无法在较短时间内完成推物目标。

随着训练推进，后期三个指标同步改善：平均回合长度从约 `88` 步下降到 `48.51` 步，平均奖励从约 `-88` 提升到 `-47.76`，成功率从约 `12%` 提升到 `75%`。由于当前任务采用稀疏奖励，每失败一步通常带来 `-1` 奖励，因此 `PPO_2.csv` 与 `PPO_2 (1).csv` 呈现接近相反的数值关系是合理的。

最后 10 个记录点的成功率均值约为 `66%`，说明模型在训练后期已经学到有效推物策略，但仍存在一定波动。如果继续训练或调参，可以重点观察成功率是否继续上升，以及平均回合长度是否继续下降。

## 测试模型

当前仓库已包含模型文件 `model/PPO_push_with_gif.zip`。评估时建议显式传入模型路径：

```bash
python ppo_push/test/test_push_model.py --model-path model/PPO_push_with_gif.zip --episodes 10
```

## 训练结果文件

- `model/PPO_push_with_gif.zip`：训练完成后保存的 PPO 模型。
- `gifs/Push_Sparse_*.gif`：训练过程中每隔 `10_000` step 保存一次策略效果。
- `tb_logs/PPO_*/`：Stable-Baselines3 写入的 TensorBoard 事件文件。
- `PPO_2.csv`、`PPO_2 (1).csv`、`PPO_2 (2).csv`：从 TensorBoard 导出的训练指标曲线。
- `ppo_push_train_with_gif_time.txt`：训练脚本记录的总耗时。
