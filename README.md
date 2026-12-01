# FedAS Personalized Federated Learning Project

This repository implements the experiments for parts a–d of the COMP 895 course project. It builds on a pinned revision of the official [FedAS](https://github.com/xiyuanyang45/FedAS) implementation and simulates a server and multiple clients sequentially on one workstation with one GPU. It includes:

- A CIFAR-10 reproduction comparing FedPer with the official FedAS implementation.
- Four ablations that test Parameter Alignment (PA) and Client Synchronization (CS) separately and together.
- A custom `FedAS-PG` variant that adjusts aggregation weights for gaps in client participation.
- Deterministic data partitioning, experiment manifests, structured logs, and tools for summarizing and plotting results.
- Fast CPU-only tests and project checks, plus a separate check for the lab GPU environment.

See [UPSTREAM.md](UPSTREAM.md) for the upstream repository, pinned commit, and project changes. The original root-level `main.py` is separate from the experiment framework. The scripts in `scripts/` launch training through `system/main.py`.

## Experimental design

The formal CIFAR-10 experiments use 20 clients, a Dirichlet partition with `alpha=0.1`, 40 global rounds, and five local epochs per round. Clients train with SGD at a learning rate of 0.005 and a batch size of 16. The reproduction uses a participation rate of `P=0.6`, so 12 of the 20 clients train in each round.

| Experiment | PA | CS with t-FIM weighting | Participation gap penalty |
|---|---:|---:|---:|
| FedPer | — | — | — |
| FedAS-base | off | off | off |
| FedAS-PA | on | off | off |
| FedAS-CS | off | on | off |
| FedAS-official | on | on | off |
| FedAS-PG | on | on | on |

FedAS-PG adjusts the trace of the Fisher information matrix (t-FIM) score for client `i` in round `t`, then normalizes the adjusted scores across accepted uploads.

```text
gap_i(t)   = max(0, t - last_participation_round_i - 1)
score_i    = FIM_i / (1 + gap_i)^lambda
weight_i   = score_i / sum_j(score_j)
```

A client's first contribution has a gap of zero. Setting `lambda=0` recovers ordinary t-FIM weighting. In this synchronous simulation, the gap counts rounds missed between contributions. Each returning client trains on the backbone it receives in the current round.

## 1. Check the lab environment

After pulling the repository on the lab workstation, activate the environment and run both checks.

```bash
cd /path/to/COMP-895-FL-final
conda activate FL-final
python scripts/check_lab_environment.py
PYTHON_BIN="$(command -v python)" bash scripts/check_project.sh
```

`check_lab_environment.py` checks PyTorch, CUDA, the GPU, and the main dependencies. `check_project.sh` compiles the Python files, runs the fast tests, checks shell syntax, and expands every experiment manifest. On the lab machine, the CUDA 13.0 version shown by the NVIDIA driver is the newest version the driver supports. PyTorch 2.0.1 uses its bundled CUDA 11.8 runtime on that driver.

## 2. Generate the federated CIFAR-10 partitions

Start with the five-client partition and run the smoke tests.

```bash
bash scripts/generate_cifar10.sh smoke
python scripts/check_lab_environment.py \
  --dataset-name Cifar10_dir_n5_a0p1_s0_tr0p75_unbalanced
bash scripts/run_smoke.sh
```

Once the smoke tests finish, generate and check the formal 20-client partition.

```bash
bash scripts/generate_cifar10.sh formal
python scripts/check_lab_environment.py \
  --dataset-name Cifar10_dir_n20_a0p1_s0_tr0p75_unbalanced
```

On the first run, torchvision downloads CIFAR-10. The repository's `.gitignore` excludes the raw data and generated `.npz` files. The generator prints `DATASET_NAME` and `DATASET_PATH`. Check that the dataset name matches the experiment manifest.

## 3. Preview and run the formal experiments

All experiment launchers accept `--dry-run`. Use it to inspect the training commands before starting a run.

```bash
bash scripts/run_reproduction.sh --dry-run
bash scripts/run_ablation.sh --dry-run
bash scripts/run_pg.sh --dry-run
```

Run the FedPer and FedAS reproduction:

```bash
bash scripts/run_reproduction.sh
```

Run the four PA and CS ablations:

```bash
bash scripts/run_ablation.sh
```

Run the two ordinary FedAS controls and the FedAS-PG experiments for `P ∈ {0.2, 0.6}` and `lambda ∈ {0, 0.5, 1}`:

```bash
bash scripts/run_pg.sh
```

Use `--only` to run or rerun a single experiment by name.

```bash
bash scripts/run_ablation.sh --only ablation-pa
bash scripts/run_pg.sh --only pg-p0.2-l0.5
```

The default configuration selects GPU 0. To use physical GPU 1 when it is less busy, set the device for the launcher.

```bash
CUDA_VISIBLE_DEVICES=1 bash scripts/run_reproduction.sh
```

The launcher respects an existing `CUDA_VISIBLE_DEVICES` setting and records the visible device in the run's `config.json`. In the example above, the process sees physical GPU 1 as logical device `cuda:0`. The launcher starts each training command from `system/` so that the upstream code can resolve its relative paths.

## 4. Result files

Each experiment group writes to its own directory.

```text
results/smoke/
results/reproduction/
results/ablation/
results/pg/
```

Each run gets a directory whose name includes a configuration hash. Repeating the same configuration creates a new directory with a suffix such as `-r02`, preserving earlier results.

| File | Contents |
|---|---|
| `config.json` | Full parameters, Git commit SHA, working tree status, Python version, and platform details. |
| `round_metrics.csv` | Weighted and macro accuracy, standard deviation across clients, loss, elapsed time for the preceding round, and the clients whose updates produced the evaluated model. |
| `client_metrics.csv` | Personalized test results for each client. |
| `aggregation_weights.csv` | Aggregation diagnostics for applicable runs, including t-FIM scores and weights. PG runs also record participation gaps and adjusted scores. |
| `summary.json` | Final accuracy, best accuracy, and the round when the best accuracy occurred. |
| `run.log` | Text log, excluded from Git by default. |
| `compat_metrics.h5`, `global_model.pt` | Per-run metrics and model checkpoint, excluded from Git by default. |

The primary metric for comparison with the paper is personalized test accuracy weighted by each client's test sample count. It gives each test image equal weight. The macro mean gives each client equal weight, and the standard deviation describes the spread in accuracy across clients.

## 5. Summarize and plot results

The summary tool accepts a single experiment directory or the entire `results/` tree. To produce an inventory across groups, run:

```bash
python analysis/summarize_results.py results \
  --output results/summary.csv \
  --allow-mixed
```

Generate accuracy curves by round and bar charts of final accuracy for each experiment group:

```bash
python analysis/plot_results.py results/reproduction \
  --output-dir results/figures/reproduction
python analysis/plot_results.py results/ablation \
  --output-dir results/figures/ablation
python analysis/plot_results.py results/pg \
  --output-dir results/figures/pg
```

The plotting tool reads saved CSV and JSON files, so you can regenerate figures without retraining. See the [draft answers for parts a–d](docs/report/a-d-draft.md) and the [experiment checklist](docs/report/experiment-checklist.md) for the report and run records.

## 6. Recommended run order

1. Run `check_lab_environment.py` and `check_project.sh`.
2. Generate the five-client partition and complete all three smoke runs.
3. Generate the formal 20-client partition.
4. Run the reproduction, followed by the ablations.
5. Run the PG pilot. Keep the results for every lambda available before choosing a nonzero value to discuss in the report.
6. Generate the summary and figures.
7. Record the actual commands, commit, run times, and any problems in the checklist.
8. Use the saved experiment artifacts to verify every number reported in parts a–d.

If lab time is limited, prioritize the full 20-client reproduction and all four ablations at their specified settings. If you reduce the number of additional seeds or PG extension runs, document that change in the report.

## 7. Troubleshooting

- **Missing client data.** If a `FileNotFoundError` points to `dataset/.../train/0.npz`, run `generate_cifar10.sh` with the `smoke` or `formal` argument required by the manifest. Verify the partition with `check_lab_environment.py --dataset-name ...`.
- **PyTorch reports CUDA unavailable.** Confirm that `FL-final` is active, then inspect the full output of `nvidia-smi` and `python scripts/check_lab_environment.py`.
- **Interrupted run.** Rerun the same `--only` command. The logger starts a fresh run in a directory such as `-r02` and preserves the partial output. The analysis tools reject round metrics with missing rounds.
- **Incompatible configurations in a summary.** Summarize runs with matching dataset and model settings together. Use `--allow-mixed` when you need an inventory of different configurations. Plot comparisons require compatible configurations.
- **NaN or infinite t-FIM scores.** Keep the configuration and log for the affected run. FedAS-PG records any fallback it uses. Preserve the official baseline when reporting results and disclose any change to its implementation.
