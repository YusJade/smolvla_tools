# `smolvla_tools` — SmolVLA ManiSkill 数据采集、训练与可视化测评工具集

本仓库在不修改 `TRAJ` 源码的前提下，通过导入封装 `TRAJ` 模块，提供面向 **SmolVLA + ManiSkill（`StackCube-v1` / `PlugCharger-v1`）** 的一站式数据采集、训练与可视化测评脚本。

默认从同级目录 `../TRAJ` 查找 `TRAJ` 仓库，也可通过环境变量 `TRAJ_ROOT=/path/to/TRAJ` 或命令行 `--traj-root` 指定。

## 目录结构

```
smolvla_tools/
├── collect_dataset.py      # 按种子/种子范围采集专家数据（支持单 seed 多轨迹）并导出 LeRobot(smolvla)
├── train_smolvla.py        # 训练 SmolVLA（支持内联生成数据或复用数据集、ID/OOD 周期性测评），输出时间戳目录
├── eval_smolvla.py         # 指定种子测评 SmolVLA，生成双视角 HUD MP4 视频与总览拼接视频
├── common.py               # TRAJ 路径加载、种子解析、数据集种子反查、配置读写与日志双写
├── plotting.py             # 训练损失 JSONL 记录与损失/学习率/ID+OOD 测评曲线绘制（PNG）
├── video_utils.py          # 双视角（Exterior | Wrist）HUD 合成与 MP4 拼接
├── run_collect.sh          # Bash 快捷入口（可通过 PYTHON_BIN 指定解释器）
├── run_train.sh
├── run_eval.sh
└── configs/
    └── default_stack_cube.yaml
```

## 1. 种子语法与单 Seed 多轨迹

- **离散种子**：`--seeds 3000`、`--seeds 3000,3005,3010`、`--seeds 3000-3005,3010`
- **闭区间范围**：`--seed-range 3000:3019`、`--seed-range 3000:3020:2`
- **分区检查**：`TRAJ` 默认允许任意非负整数种子（`train`/`eval` 仅作为默认范围和目录标签；如需恢复严格分区校验可设置 `TRAJ_STRICT_SEEDS=1`）。
- **数据集配置落盘**：每次采集都会在输出目录内同步写入可直接复跑的 `collect_config.yaml`、`collect_config.json` 与 `collection_manifest.json`。
- **单个 seed 生成多种轨迹**：
  - `clean` 模式：`--trajs-per-seed N`（`N > 1` 时自动开启安全规划微扰 `CleanJitterInterceptor`，对 pre-grasp/lift 高度、抓取 XY/yaw 偏置与夹爪保持步数做有界采样，第 0 条保持标准规划，其余 `N-1` 条生成不同成功轨迹）。
  - `perturbed` 模式：`--perturbed-per-seed M`（循环搭配 E1–E4 扰动与不同随机子种子，仅保留验证恢复成功的轨迹）。
  - `both` 模式：对同一组 seed 同时采集 clean 与 perturbed 多轨迹。

```bash
# 单个 seed=3000 生成 4 条不同 clean 轨迹 + 2 条 E1-E4 恢复轨迹（4 进程并行），并导出 LeRobot(smolvla)
./run_collect.sh \
  --task StackCube-v1 \
  --seeds 3000 \
  --mode both \
  --trajs-per-seed 4 \
  --perturbed-per-seed 2 \
  --num-workers 4 \
  --output-dir ./datasets/seed3000_multi
```

## 2. 训练 SmolVLA（含分布内 ID + 分布外 OOD 周期性测评）

支持两种入口：
1. 传 `--seed-range` / `--seeds`：自动完成「采集 HDF5 → 导出 LeRobot(`smolvla`) → 训练」；
2. 传 `--dataset-dir`：直接复用已导出的 LeRobot 数据集。

默认使用 9D state（`[q1..q7, gripper, v_t]`，与 `TRAJ` SmolVLA 兼容），传 `--no-value-state` 切换 8D state。

### 在训练配置文件中配置分布内（ID）与分布外（OOD）测评

在 `configs/default_stack_cube.yaml` 的 `train:` 段下可独立配置 `id_eval` 与 `ood_eval`：

```yaml
train:
  best_metric: auto          # auto (ood > id > loss) | ood | id | loss
  id_eval:
    enabled: true
    interval: 1000
    # 不填 seeds / seed_range 时，自动从本次训练集种子（或 --dataset-dir 的 meta/episodes.jsonl）抽取前 max_episodes 个
    max_episodes: 10
    save_video: false
    inject_perturbation: false
  ood_eval:
    enabled: true
    interval: 1000
    seed_range: "5000:5009"
    save_video: false
    inject_perturbation: false
```

- CLI 参数可随时覆盖 YAML，例如 `--id-eval-interval 500`、`--id-eval-seeds 3000,3001`、`--no-ood-eval`、`--best-metric id`。
- 开启后，ID 与 OOD 成功率会同步记录在 `metrics/eval_history.json`，并同图绘制在 `metrics/loss_curve.png` 的测评子图中。

### 启动训练示例

```bash
# 方式 A：使用 YAML 配置按种子范围一键生成数据并训练（自动跑 ID + OOD 测评）
./run_train.sh \
  --config configs/default_stack_cube.yaml \
  --tag exp1

# 方式 B：复用已有数据集（ID 测评自动从数据集 meta/episodes.jsonl 反查训练种子）
./run_train.sh \
  --config configs/default_stack_cube.yaml \
  --dataset-dir ./datasets/seed3000_multi/lerobot_smolvla \
  --steps 2000 \
  --best-metric id \
  --tag reuse_ds
```

每次训练都会自动创建带时间戳的产出目录：

```
datasets/
└── <task>_<mode>_s<seed摘要>[_t<T>][_p<P>]_n<总条数>_<8d|9d>/
    ├── collect_config.yaml     # 可直接传给 ./run_collect.sh --config 复现采集
    ├── collect_config.json
    ├── collection_manifest.json
    ├── hdf5/
    └── lerobot_smolvla/

runs/<YYYYMMDD_HHMMSS>_<task>[_<tag>]/
├── config.yaml                 # 完整解析后的配置（含数据采集 manifest 与 ID/OOD 测评配置）
├── config.json
├── train.log                   # 完整控制台日志
├── dataset -> ../../datasets/<dataset_name>   # 软链指向 datasets/ 中的数据集（同名已存在默认自动复用，可 --force-recollect 重采）
├── checkpoints/
│   ├── step_001000/            # EMA 权重 + smolvla_norm_stats.json
│   ├── latest -> step_XXXXXX
│   └── best   -> step_XXXXXX
├── metrics/
│   ├── loss_history.jsonl      # 每步 loss / lr / sec_per_step / peak_vram_gib
│   ├── loss_curve.png          # 原始损失 + 滑动平均 + 学习率 + ID/OOD 成功率曲线
│   ├── eval_history.json
│   └── train_summary.json
└── evals/
    ├── id/                     # 分布内测评摘要与可选视频
    └── ood/                    # 分布外测评摘要与可选视频
```

## 3. 测评 SmolVLA 并生成可视化视频

```bash
# 指定离散种子测评并生成双视角 HUD 视频 + 总览拼接视频
./run_eval.sh \
  --task StackCube-v1 \
  --checkpoint-dir ./runs/<RUN_DIR>/checkpoints/best \
  --seeds 5000,5003,5010 \
  --tag best_ckpt

# 测评训练集诊断种子（放开分区）+ 启用对抗扰动恢复测评 + 同时保存 HDF5
./run_eval.sh \
  --task StackCube-v1 \
  --checkpoint-dir ./runs/<RUN_DIR>/checkpoints/latest \
  --seeds 3000,3001 \
  --allow-any-seed \
  --inject-perturbation \
  --save-hdf5
```

测评输出目录结构：

```
evals/<YYYYMMDD_HHMMSS>_<task>[_<tag>]/
├── config.yaml / config.json
├── eval_summary.json
├── _result.txt
├── videos/
│   ├── ep_0000_seed_5000_SUCCESS.mp4   # 双视角并排 (Exterior | Wrist) + 顶部 HUD 状态栏
│   ├── ...
│   └── overview_all_episodes.mp4       # 多集拼接总览视频（加 --no-overview-video 可关闭）
└── trajectories/                       # 可选（加 --save-hdf5 时保存）
```

## 4. 无 GPU 本地冒烟验证

在没有 GPU 的机器上，可指定安装了 `TRAJ` 依赖的 Python 解释器，配合 `--sim-backend mock`、`--mock-train` 与 `--policy-backend scripted` 验证完整数据流、ID/OOD 周期性测评、损失曲线与 HUD 视频生成：

```bash
PYTHON_BIN=../TRAJ/.venv/bin/python ./run_train.sh \
  --config configs/default_stack_cube.yaml \
  --seeds 3000,3001 --collect-mode both \
  --trajs-per-seed 2 --perturbed-per-seed 1 \
  --sim-backend mock --mock-train \
  --steps 20 --save-interval 10 --log-interval 10 \
  --id-eval-interval 10 --ood-eval-interval 10 --ood-eval-seeds 5000,5001 \
  --tag smoke_id_ood

PYTHON_BIN=../TRAJ/.venv/bin/python ./run_eval.sh \
  --task StackCube-v1 --policy-backend scripted --seeds 42,5000 \
  --allow-any-seed --sim-backend mock --tag smoke_eval
```
