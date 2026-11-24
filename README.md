# FedAS Personalized Federated Learning Project

本仓库是 COMP 895 课程项目 a–d 的可复现实验实现。它基于固定版本的官方
[FedAS](https://github.com/xiyuanyang45/FedAS) 代码，在单机单 GPU 上依次模拟服务器和多个客户端，并增加：

- FedPer 与 FedAS 官方实现的 CIFAR-10 复现实验；
- Base、PA-only、CS-only、PA+CS 四组消融；
- 自定义 `FedAS-PG`（participation-gap-aware aggregation）；
- 确定性数据划分、实验清单、结构化日志、汇总与绘图工具；
- 不依赖 GPU 的快速单元/结构检查，以及实验室 GPU 环境检查。

官方代码的来源、固定 commit 和项目改动见 [UPSTREAM.md](UPSTREAM.md)。项目根目录原有的 `main.py` 未被实验框架使用；训练入口是 `system/main.py`，通常应通过 `scripts/` 中的命令启动。

## 实验设计

正式实验使用 CIFAR-10、20 clients、Dirichlet `alpha=0.1`、40 global rounds、5 local epochs、batch size 16、SGD learning rate 0.005。复现组的 client participation ratio 为 `P=0.6`，即每轮选择 12/20 个客户端。

可运行的算法名称如下：

| 实验名 | PA | t-FIM CS | participation gap |
|---|---:|---:|---:|
| FedPer | — | — | — |
| FedAS-base | off | off | off |
| FedAS-PA | on | off | off |
| FedAS-CS | off | on | off |
| FedAS-official | on | on | off |
| FedAS-PG | on | on | on |

FedAS-PG 对客户端 `i` 在轮次 `t` 的 t-FIM 分数使用：

```text
gap_i(t)   = max(0, t - last_participation_round_i - 1)
score_i    = FIM_i / (1 + gap_i)^lambda
weight_i   = score_i / sum_j(score_j)
```

首次参与的 gap 定义为 0；`lambda=0` 与普通 t-FIM 权重相同。这里衡量的是同步模拟中的 participation gap，而不是异步系统里的旧模型更新。

## 1. 实验室环境检查

在实验室电脑拉取代码后：

```bash
cd /path/to/COMP-895-FL-final
conda activate FL-final
python scripts/check_lab_environment.py
PYTHON_BIN="$(command -v python)" bash scripts/check_project.sh
```

第一条命令会检查 PyTorch、CUDA、GPU 和主要依赖；第二条会编译所有 Python 文件、运行全部快速测试、检查 shell 语法，并展开所有实验清单。NVIDIA 驱动显示的 CUDA 13.0 是驱动支持上限，PyTorch 2.0.1 使用自己的 CUDA 11.8 runtime，两者可以共存。

## 2. 生成 CIFAR-10 联邦划分

先生成 5-client 小型划分并跑 smoke test：

```bash
bash scripts/generate_cifar10.sh smoke
python scripts/check_lab_environment.py \
  --dataset-name Cifar10_dir_n5_a0p1_s0_tr0p75_unbalanced
bash scripts/run_smoke.sh
```

确认 smoke run 完成后，生成正式的 20-client 划分：

```bash
bash scripts/generate_cifar10.sh formal
python scripts/check_lab_environment.py \
  --dataset-name Cifar10_dir_n20_a0p1_s0_tr0p75_unbalanced
```

第一次会从 torchvision 下载 CIFAR-10。原始数据和生成的 `.npz` 已由 `.gitignore` 排除。生成器会打印 `DATASET_NAME` 与 `DATASET_PATH`，其名称必须与配置清单一致。

## 3. 先预览，再运行正式实验

所有 launcher 都支持 `--dry-run`，建议先核对命令：

```bash
bash scripts/run_reproduction.sh --dry-run
bash scripts/run_ablation.sh --dry-run
bash scripts/run_pg.sh --dry-run
```

运行 FedPer 与 FedAS 复现：

```bash
bash scripts/run_reproduction.sh
```

运行 PA/CS 消融：

```bash
bash scripts/run_ablation.sh
```

运行两组普通 FedAS 对照，以及 FedAS-PG 的 `P ∈ {0.2, 0.6}` 与 `lambda ∈ {0, 0.5, 1}`：

```bash
bash scripts/run_pg.sh
```

可用 `--only` 单独运行或重跑某一项，例如：

```bash
bash scripts/run_ablation.sh --only ablation-pa
bash scripts/run_pg.sh --only pg-p0.2-l0.5
```

默认使用配置中的 GPU 0。若 GPU 1 更空闲，可直接保留可追踪的环境选择：

```bash
CUDA_VISIBLE_DEVICES=1 bash scripts/run_reproduction.sh
```

程序不会覆盖已经存在的 `CUDA_VISIBLE_DEVICES`；运行目录的 `config.json` 会记录实际可见设备。在进程内部，这张物理 GPU 会映射成逻辑 `cuda:0`。每个命令从 `system/` 作为工作目录启动，以兼容官方代码的相对路径。

## 4. 结果文件

各组实验分别写入：

```text
results/smoke/
results/reproduction/
results/ablation/
results/pg/
```

每个 run 使用由配置哈希构成的唯一目录。若同名目录已存在，会创建 `-r02` 等新目录，不会覆盖旧结果。主要文件是：

- `config.json`：完整参数、Git SHA、dirty 状态、Python/平台信息；
- `round_metrics.csv`：每轮 weighted/macro accuracy、client 标准差、loss、上一轮耗时和产生当前模型的 client；
- `client_metrics.csv`：每个 client 的个性化测试结果；
- `aggregation_weights.csv`：t-FIM、gap、调整后分数与聚合权重；
- `summary.json`：final/best accuracy 与 best round；
- `run.log`：文本日志（默认不提交 Git）；
- run-scoped 的 `compat_metrics.h5` 与 `global_model.pt`（默认不提交 Git）。

论文对比的主指标是按 client 测试样本数加权的 personalized test accuracy。macro mean 与 client 标准差只作为补充诊断，不应混写为同一个指标。

## 5. 汇总与绘图

汇总某一组或整个 `results/`：

```bash
python analysis/summarize_results.py results \
  --output results/summary.csv \
  --allow-mixed
```

生成 accuracy-vs-round 曲线和最终 accuracy 柱状图：

```bash
python analysis/plot_results.py results/reproduction \
  --output-dir results/figures/reproduction
python analysis/plot_results.py results/ablation \
  --output-dir results/figures/ablation
python analysis/plot_results.py results/pg \
  --output-dir results/figures/pg
```

这些图只读取机器生成的 CSV/JSON，不需要重新训练。课程答案草稿见 [docs/report/a-d-draft.md](docs/report/a-d-draft.md)，实验执行与记录清单见 [docs/report/experiment-checklist.md](docs/report/experiment-checklist.md)。

## 6. 建议执行顺序

1. `check_lab_environment.py` 与 `check_project.sh`。
2. 生成 5-client 数据并完成三项 smoke runs。
3. 生成 20-client 正式数据。
4. 跑 reproduction，再跑 ablation。
5. 跑 PG pilot；公开保留所有 lambda 结果，再确定报告中的非零 lambda。
6. 生成 summary 与 figures。
7. 将实际命令、commit、运行时间和异常填入 checklist。
8. 只把已有 artifact 支持的数字写入 a–d 报告。

如果正式实验时间过长，优先保证 20-client reproduction 和四项 ablation；不要静默缩短这些配置。可以缩减的只应是额外 seed 或 PG 扩展实验，并在报告中明确说明。

## 7. 常见问题

- `FileNotFoundError` 指向 `dataset/.../train/0.npz`：先运行与清单对应的 `generate_cifar10.sh smoke|formal`，再用 `check_lab_environment.py --dataset-name ...` 检查。
- PyTorch 显示 CUDA unavailable：确认已经激活 `FL-final`，再检查 `nvidia-smi` 和 `python scripts/check_lab_environment.py` 的完整输出。
- 某个 run 中断：直接重跑同一 `--only` 命令。logger 会新建 `-r02` 目录，不会续写或覆盖半成品；分析工具会拒绝缺轮次的完整 CSV。
- 汇总提示配置不兼容：分别汇总相同数据/模型设置，或仅在确实需要清单式总览时使用 `--allow-mixed`。绘图比较始终要求兼容配置。
- t-FIM 为 NaN/Inf：保留该 run 的配置和日志。FedAS-PG 会记录 fallback；不要为了得到更好的数字静默修改官方 baseline。
