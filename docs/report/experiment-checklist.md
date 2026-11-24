# Laboratory Experiment Checklist

Use this file as a run log. Keep commands and artifact paths; do not paste large console logs into the report.

## Repository and environment

- [ ] Record Git SHA: `git rev-parse HEAD`
- [ ] Record dirty state: `git status --short`
- [ ] Activate `FL-final`.
- [ ] Run `python scripts/check_lab_environment.py`.
- [ ] Run `PYTHON_BIN="$(command -v python)" bash scripts/check_project.sh`.
- [ ] Record selected GPU and free memory from `nvidia-smi`.

## Data

- [ ] Generate smoke partition with `bash scripts/generate_cifar10.sh smoke`.
- [ ] Confirm five train and five test `.npz` files.
- [ ] Run the three smoke experiments and inspect each artifact directory.
- [ ] Generate formal partition with `bash scripts/generate_cifar10.sh formal`.
- [ ] Confirm 20 train and 20 test `.npz` files.
- [ ] Preserve `dataset/Cifar10_dir_n20_a0p1_s0_tr0p75_unbalanced/config.json` with the experiment notes.

## Formal runs

- [ ] Preview each manifest with `--dry-run`.
- [ ] Run `bash scripts/run_reproduction.sh`.
- [ ] Run `bash scripts/run_ablation.sh`.
- [ ] Run `bash scripts/run_pg.sh`.
- [ ] Confirm the PG directory contains ordinary FedAS controls at both P=0.2 and P=0.6.
- [ ] Record start/end time and any interrupted or restarted run.
- [ ] Check `aggregation_weights.csv` for non-finite values or fallback events.
- [ ] Confirm P=0.6 rounds select 12 clients and P=0.2 rounds select 4 clients.
- [ ] If using GPU 1, launch with `CUDA_VISIBLE_DEVICES=1` and confirm `config.json` records it.

## Analysis

- [ ] Generate `results/summary.csv`.
- [ ] Generate reproduction, ablation, and PG figures.
- [ ] Select a nonzero PG lambda using the declared pilot rule; retain all pilot rows.
- [ ] Compare `lambda=0` weights/results with ordinary FIM aggregation as a sanity check.
- [ ] Fill report placeholders only from saved CSV/JSON artifacts.
- [ ] Note any difference from the paper's settings or official-code behavior.

## Submission safety

- [ ] Do not commit raw CIFAR downloads, client `.npz`, model checkpoints, `.h5`, or `run.log`.
- [ ] Do commit the code, manifests, compact CSV/JSON results, figures, and completed report.
- [ ] Re-run the project checks from a clean checkout or lab pull.
- [ ] Verify README commands still match the committed manifests.
