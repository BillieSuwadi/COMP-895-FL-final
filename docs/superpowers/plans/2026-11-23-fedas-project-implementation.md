# FedAS Course Project Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible FedAS course project that answers questions a-d with an official-code baseline, focused CIFAR-10 reproduction, PA/CS ablation, FedAS-PG modification, validation, artifacts, and run documentation.

**Architecture:** Vendor the pinned official FedAS tree at the repository root to preserve its import behavior, then add narrowly scoped project modules for deterministic configuration, participation-gap aggregation, structured logging, experiment launchers, analysis, tests, and documentation. Preserve `FedAS-official`; route modified behavior through an explicit FedAS-PG server and named experiment configurations.

**Tech Stack:** Python 3.10, PyTorch 2.0.1, torchvision 0.15.2, NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, h5py 3.12.1, matplotlib 3.9.2, seaborn 0.13.2, pytest, Bash, Git.

**Spec:** `docs/superpowers/specs/2026-11-23-fedas-project-design.md`

## Global Constraints

- Pin upstream `https://github.com/xiyuanyang45/FedAS.git` at commit `1a4f5fdb0111a11e92559f6caaa1392e4c181ac1`.
- Preserve identifiable `FedAS-official` behavior; algorithmic changes must use new classes or explicit variant routing.
- Formal reproduction uses CIFAR-10, Dirichlet `beta=0.1`, `P=0.6`, 20 clients, 40 rounds, 5 local epochs, batch size 16, SGD learning rate 0.005, seed 0.
- FedAS-PG uses `gap=max(0, t-last_round-1)`, first-participation gap zero, and `score=alpha/(1+gap)^lambda`.
- Primary accuracy is sample-count-weighted personalized test accuracy; macro per-client mean/std are diagnostics.
- Do not overwrite or accidentally commit the user's current `main.py` or `.idea` state.
- Do not commit CIFAR downloads, large checkpoints, temporary results, or credentials.
- Full training runs and authoritative tests execute in the laboratory `FL-final` environment; local verification may be syntax/static only.

## Review Focus

- A cached partition requested with a different beta/client-count/seed must be rejected or written to a distinct path; Task 2 tests the cache key and manifest.
- Zero, negative, NaN, or infinite FIM inputs must never emit invalid PG weights; Task 4 tests validation and deterministic fallback.
- A first-time or consecutively selected client must have gap zero, while skipped rounds must produce the exact positive gap; Task 4 tests all three histories.
- Variant names must map to exactly the intended PA/CS/PG switches without silent overlap; Task 5 tests the full mapping table.
- Results from two runs must never overwrite each other or be mixed across weighted/macro metrics; Task 6 tests unique run directories and explicit metric columns.

---

### Task 1: Vendor and document the pinned upstream baseline

**Files:**
- Create: `dataset/**` from the pinned upstream snapshot
- Create: `system/**` from the pinned upstream snapshot
- Create: `UPSTREAM.md`
- Create: `.gitignore`
- Create: `requirements-project.txt`
- Create: `environment-linux.yml`
- Test: `tests/test_upstream_layout.py`

**Interfaces:**
- Consumes: the pinned GitHub commit from Global Constraints.
- Produces: importable `dataset` and `system` trees; provenance documentation; environment manifests used by every later task.

- [ ] **Step 1: Write the failing upstream-layout test**

Create `tests/test_upstream_layout.py` with assertions that `system/main.py`, `system/flcore/clients/clientas.py`, `system/flcore/servers/serveras.py`, `system/flcore/servers/serverper.py`, `dataset/generate_cifar10.py`, and `dataset/utils/dataset_utils.py` exist, and that `UPSTREAM.md` contains the pinned SHA.

- [ ] **Step 2: Run the focused test and verify it fails**

Run: `pytest tests/test_upstream_layout.py -v`

Expected: FAIL because the upstream tree and provenance file do not exist.

- [ ] **Step 3: Import the pinned snapshot**

Clone the official repository into a temporary directory, check out the pinned commit, copy only tracked project files into the current repository, and omit nested `.git`, `.DS_Store`, generated data, models, and results.

- [ ] **Step 4: Add provenance, ignores, and environment manifests**

`UPSTREAM.md` must record URL, SHA, import date, preserved official quirks, and every later compatibility/algorithm deviation. `.gitignore` must exclude `.idea/`, Python caches, virtual environments, CIFAR raw/generated arrays, models, large HDF5/checkpoints, and temporary run files while allowing compact CSV/JSON/figures. `requirements-project.txt` and `environment-linux.yml` must use the user-supplied direct versions.

- [ ] **Step 5: Remove only startup-blocking unused imports**

Delete the unused `torchviz` import from `system/flcore/clients/clientas.py` and document this non-algorithmic change in `UPSTREAM.md`.

- [ ] **Step 6: Run the focused test**

Run: `pytest tests/test_upstream_layout.py -v`

Expected: PASS.

- [ ] **Step 7: Commit only Task 1 files**

Stage the upstream tree, provenance, ignore rules, environment manifests, and test explicitly; do not stage root `main.py` or `.idea`.

### Task 2: Make CIFAR-10 partitioning configurable and cache-safe

**Files:**
- Modify: `dataset/generate_cifar10.py`
- Modify: `dataset/utils/dataset_utils.py`
- Create: `dataset/utils/partition_config.py`
- Test: `tests/test_partition_config.py`

**Interfaces:**
- Consumes: upstream `separate_data`, `split_data`, and `save_file` behavior.
- Produces: `PartitionConfig`, `build_partition_dir(config) -> pathlib.Path`, `manifest_matches(path, config) -> bool`, and CLI arguments `--num-clients`, `--alpha`, `--seed`, `--train-ratio`, `--partition`, and `--balance`.

- [ ] **Step 1: Write failing partition-configuration tests**

Test that identical configurations create identical directory keys; changing alpha, client count, seed, or train ratio changes the key; invalid alpha/client-count/train-ratio values raise `ValueError`; and a mismatched manifest is not accepted as cached data.

- [ ] **Step 2: Run the focused tests and verify failure**

Run: `pytest tests/test_partition_config.py -v`

Expected: FAIL because `partition_config.py` does not exist.

- [ ] **Step 3: Implement `PartitionConfig` and cache keys**

Create an immutable dataclass with exact typed fields and validation. Build deterministic directory names containing dataset, partition, client count, alpha, seed, balance, and train ratio; serialize all fields to `config.json`.

- [ ] **Step 4: Parameterize dataset utilities**

Replace module-global partition settings with explicit parameters passed from `generate_cifar10.py`. Use independent seeded NumPy/random generators where practical and ensure per-client class histograms remain in the manifest.

- [ ] **Step 5: Add a backward-compatible CLI**

Support the documented flag-based invocation and retain the upstream positional invocation only as a compatibility path with explicit warnings/defaults.

- [ ] **Step 6: Run focused tests**

Run: `pytest tests/test_partition_config.py -v`

Expected: PASS.

- [ ] **Step 7: Commit Task 2 files**

Stage only dataset configuration changes and their tests.

### Task 3: Add deterministic runtime configuration and run identity

**Files:**
- Create: `system/utils/experiment_config.py`
- Modify: `system/main.py`
- Test: `tests/test_experiment_config.py`

**Interfaces:**
- Consumes: upstream argparse namespace.
- Produces: `set_global_seed(seed: int, deterministic: bool) -> None`, `resolved_run_config(args) -> dict`, `build_run_id(config: Mapping[str, object]) -> str`, and CLI arguments `--seed`, `--deterministic`, `--output-dir`, `--run-name`, `--fedas-variant`, and `--pg-lambda`.

- [ ] **Step 1: Write failing run-configuration tests**

Test stable run IDs for identical resolved configurations, changed IDs for meaningful parameter changes, sanitized run names, boolean parsing that correctly handles true and false, and rejection of unsupported variants or negative lambda.

- [ ] **Step 2: Run tests and verify failure**

Run: `pytest tests/test_experiment_config.py -v`

Expected: FAIL because the configuration module does not exist.

- [ ] **Step 3: Implement seed and run-identity helpers**

Hash a canonical sorted JSON representation for the immutable configuration suffix; keep timestamps out of the configuration hash so repeated configurations are recognizable.

- [ ] **Step 4: Replace unsafe argparse booleans and expose project flags**

Use `store_true`/`store_false` or a tested string parser instead of `type=bool`. Set Python, NumPy, PyTorch CPU, and CUDA seeds before model/client construction; expose deterministic cuDNN behavior explicitly.

- [ ] **Step 5: Run focused tests**

Run: `pytest tests/test_experiment_config.py -v`

Expected: PASS.

- [ ] **Step 6: Commit Task 3 files**

Stage the runtime configuration module, main entry point changes, and tests.

### Task 4: Implement and verify participation-gap aggregation math

**Files:**
- Create: `system/flcore/servers/pg_aggregation.py`
- Test: `tests/test_pg_aggregation.py`

**Interfaces:**
- Produces: `ParticipationTracker(client_ids: Iterable[int])`, `ParticipationTracker.gaps(selected_ids: Sequence[int], round_index: int) -> dict[int, int]`, `ParticipationTracker.mark_participated(selected_ids, round_index) -> None`, and `participation_gap_weights(fim_values: Sequence[float], gaps: Sequence[int], lambda_: float, fallback_weights: Sequence[float] | None = None) -> WeightResult`.
- `WeightResult` contains validated `raw_fim`, `gaps`, `adjusted_scores`, `weights`, and `fallback_reason`.

- [ ] **Step 1: Write failing tracker tests**

Assert first participation gap zero, consecutive participation gap zero, a client last selected in round 1 and next selected in round 4 has gap 2, and marking a future/earlier inconsistent round raises `ValueError`.

- [ ] **Step 2: Write failing weighting tests**

Assert lambda zero equals normalized FIM; positive lambda reduces the relative weight of the larger-gap client; weights are finite/non-negative/sum to one; length mismatches, negative gaps, and negative lambda raise; and zero/NaN/infinite FIM invokes the deterministic fallback with a reason.

- [ ] **Step 3: Run focused tests and verify failure**

Run: `pytest tests/test_pg_aggregation.py -v`

Expected: FAIL because the module does not exist.

- [ ] **Step 4: Implement participation tracking**

Store `None` for never-participated clients and compute gaps before updating history. Reject unknown client IDs and non-monotonic participation updates.

- [ ] **Step 5: Implement PG weight calculation**

Use float64 NumPy calculations. If raw values or adjusted sum are invalid, normalize provided positive finite fallback weights; otherwise use uniform weights. Always return a logged reason for fallback.

- [ ] **Step 6: Run focused tests**

Run: `pytest tests/test_pg_aggregation.py -v`

Expected: PASS.

- [ ] **Step 7: Commit Task 4 files**

Stage the pure aggregation module and tests.

### Task 5: Integrate named FedAS variants and FedAS-PG server behavior

**Files:**
- Create: `system/flcore/servers/serveraspg.py`
- Create: `system/flcore/servers/fedas_variants.py`
- Modify: `system/flcore/servers/serveras.py`
- Modify: `system/main.py`
- Test: `tests/test_fedas_variants.py`
- Test: `tests/test_serveraspg.py`

**Interfaces:**
- Consumes: `ParticipationTracker`, `participation_gap_weights`, upstream `FedAS`, and the resolved configuration flags.
- Produces: `VariantSettings(use_pa: bool, use_cs: bool, use_pg: bool)`, `resolve_fedas_variant(name: str) -> VariantSettings`, and `FedASPG.aggregate_wrt_fisher(round_index: int) -> None` with diagnostics stored for logging.

- [ ] **Step 1: Write the failing variant mapping test**

Assert exact mappings: base=`False/False/False`, pa=`True/False/False`, cs=`False/True/False`, official=`True/True/False`, pg=`True/True/True`; reject unknown names.

- [ ] **Step 2: Write the failing server integration tests**

Use tiny fake client models to assert PG aggregation applies computed weights to uploaded models, only uploaded/selected clients influence the update, lambda zero matches ordinary FIM aggregation, and diagnostics contain client IDs, FIM, gap, adjusted score, weight, and fallback reason.

- [ ] **Step 3: Run focused tests and verify failure**

Run: `pytest tests/test_fedas_variants.py tests/test_serveraspg.py -v`

Expected: FAIL because variant and server modules do not exist.

- [ ] **Step 4: Implement variant resolution**

Translate names into the upstream `wo_local`/`wo_global` flags and PG dispatch without changing official defaults.

- [ ] **Step 5: Implement `FedASPG`**

Subclass the official server, reuse client training/FIM calculation, compute gaps before marking participation, aggregate uploaded models with PG weights, and expose round diagnostics. Preserve the personalized-head distribution behavior of upstream FedAS.

- [ ] **Step 6: Dispatch variants from `system/main.py`**

Select official `FedAS` or `FedASPG` based on resolved settings. Store the clear variant name in run metadata and result paths.

- [ ] **Step 7: Run focused tests**

Run: `pytest tests/test_fedas_variants.py tests/test_serveraspg.py -v`

Expected: PASS.

- [ ] **Step 8: Commit Task 5 files**

Stage only variant/PG integration and tests.

### Task 6: Add collision-safe structured experiment logging

**Files:**
- Create: `system/utils/experiment_logger.py`
- Modify: `system/flcore/servers/serverbase.py`
- Modify: `system/flcore/servers/serveras.py`
- Modify: `system/flcore/servers/serveraspg.py`
- Test: `tests/test_experiment_logger.py`

**Interfaces:**
- Consumes: run ID/config from Task 3 and per-round server/PG diagnostics from Task 5.
- Produces: `ExperimentLogger(output_root: Path, run_id: str, config: Mapping)`, `log_round(record: Mapping)`, `write_summary(summary: Mapping)`, and files `config.json`, `round_metrics.csv`, `client_metrics.csv`, `aggregation_weights.csv`, `summary.json`, and `run.log` under a unique run directory.

- [ ] **Step 1: Write failing logger tests**

Assert creation is atomic, an existing run directory is not overwritten, weighted and macro metrics use distinct columns, repeated log writes preserve round order, PG columns are explicit, and JSON/CSV files round-trip.

- [ ] **Step 2: Run the focused test and verify failure**

Run: `pytest tests/test_experiment_logger.py -v`

Expected: FAIL because the logger does not exist.

- [ ] **Step 3: Implement the logger**

Use standard-library JSON/CSV for incremental records and a temporary-directory-to-final-directory initialization step. Include Git SHA/dirty flag and environment metadata when discoverable without failing a run.

- [ ] **Step 4: Expose weighted and macro client metrics**

Extend evaluation to return/log upstream sample-weighted accuracy plus macro mean/std without changing `rs_test_acc` semantics. Log selected client IDs and elapsed time each round.

- [ ] **Step 5: Log FedAS aggregation diagnostics**

Official FedAS logs raw FIM and normalized weights; PG additionally logs gaps, adjusted scores, lambda, and fallback reason.

- [ ] **Step 6: Run focused tests**

Run: `pytest tests/test_experiment_logger.py -v`

Expected: PASS.

- [ ] **Step 7: Commit Task 6 files**

Stage logger, server instrumentation, and tests.

### Task 7: Add experiment launchers and resolved manifests

**Files:**
- Create: `configs/cifar10_smoke.json`
- Create: `configs/cifar10_reproduction.json`
- Create: `configs/cifar10_ablation.json`
- Create: `configs/cifar10_pg.json`
- Create: `scripts/generate_cifar10.sh`
- Create: `scripts/run_smoke.sh`
- Create: `scripts/run_reproduction.sh`
- Create: `scripts/run_ablation.sh`
- Create: `scripts/run_pg.sh`
- Create: `scripts/run_from_config.py`
- Test: `tests/test_experiment_manifests.py`

**Interfaces:**
- Consumes: dataset CLI, `system/main.py` flags, and named variants.
- Produces: `load_manifest(path: Path) -> dict`, `expand_runs(manifest: Mapping) -> list[list[str]]`, and non-interactive shell entry points using `PYTHON_BIN` or the active environment's `python` without hard-coded absolute paths.

- [ ] **Step 1: Write failing manifest tests**

Assert the reproduction command resolves to the exact formal parameters; `P=0.6` and 20 clients imply 12 selected clients; ablation expands to exactly four intended variants; PG expands declared P/lambda combinations; malformed or unknown fields fail before training.

- [ ] **Step 2: Run focused tests and verify failure**

Run: `pytest tests/test_experiment_manifests.py -v`

Expected: FAIL because manifests and loader do not exist.

- [ ] **Step 3: Implement manifest loading and command expansion**

Keep JSON schemas small and explicit. Support `--dry-run` to print exact commands without starting training and `--only` to select a named run.

- [ ] **Step 4: Add shell launchers**

Each script resolves the repository root, fails fast, honors `CUDA_VISIBLE_DEVICES`, and calls `scripts/run_from_config.py` with the corresponding manifest. Do not download or train during `--dry-run`.

- [ ] **Step 5: Run manifest tests and dry runs**

Run: `pytest tests/test_experiment_manifests.py -v`

Run: each launcher with `--dry-run`.

Expected: tests PASS and commands contain the exact declared parameters.

- [ ] **Step 6: Commit Task 7 files**

Stage manifests, launchers, loader, and tests.

### Task 8: Add result summarization and plotting

**Files:**
- Create: `analysis/result_io.py`
- Create: `analysis/summarize_results.py`
- Create: `analysis/plot_results.py`
- Test: `tests/test_result_analysis.py`
- Test fixture: `tests/fixtures/results/**`

**Interfaces:**
- Consumes: run directories from `ExperimentLogger`.
- Produces: `load_run(path: Path) -> RunResult`, `summarize_runs(paths) -> pandas.DataFrame`, and plotting CLI subcommands `reproduction`, `ablation`, and `pg` that save PNG/PDF without showing an interactive window.

- [ ] **Step 1: Write failing analysis tests with compact fixtures**

Assert weighted and macro fields remain distinct, best/final/best-round values are correct, mismatched dataset/partition configs cannot be silently combined, missing rounds are reported, and figures are created from fixture CSV/JSON.

- [ ] **Step 2: Run focused tests and verify failure**

Run: `pytest tests/test_result_analysis.py -v`

Expected: FAIL because analysis modules do not exist.

- [ ] **Step 3: Implement result loading and validation**

Use dataclasses for run metadata/metrics and fail with actionable messages when schema or configuration compatibility is violated.

- [ ] **Step 4: Implement summaries and plots**

Generate tidy summary CSV plus labeled accuracy curves and ablation/PG comparisons. Use the non-interactive Matplotlib `Agg` backend and include metric name, beta, P, and seed in captions/titles.

- [ ] **Step 5: Run focused tests**

Run: `pytest tests/test_result_analysis.py -v`

Expected: PASS and fixture figures exist in the test temporary directory.

- [ ] **Step 6: Commit Task 8 files**

Stage analysis code, compact fixtures, and tests.

### Task 9: Add smoke integration and syntax/structure validation

**Files:**
- Create: `tests/test_import_structure.py`
- Create: `tests/test_smoke_contract.py`
- Create: `scripts/check_project.sh`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: all project modules and launchers.
- Produces: one documented validation command that checks Python syntax, imports, unit tests, manifest dry runs, and shell syntax without launching formal training.

- [ ] **Step 1: Write import/contract tests**

Assert project-owned modules import from the repository root/system path, every manifest-referenced algorithm exists, required output schemas are consistent, and prohibited generated paths are ignored.

- [ ] **Step 2: Run focused tests and fix only discovered structural issues**

Run: `pytest tests/test_import_structure.py tests/test_smoke_contract.py -v`

Expected: PASS after minimal structural fixes.

- [ ] **Step 3: Implement `scripts/check_project.sh`**

Run `compileall`/`py_compile`, shell `bash -n`, focused project tests, and manifest `--dry-run`; fail on the first error. The script must not generate CIFAR data or start GPU training.

- [ ] **Step 4: Run the full static validation**

Run: `bash scripts/check_project.sh`

Expected: exit 0 with syntax, imports, tests, and dry-run sections passing.

- [ ] **Step 5: Commit Task 9 files**

Stage integration tests, checker, and ignore updates.

### Task 10: Document operation and draft answers a-d

**Files:**
- Create: `README.md`
- Create: `docs/report/a-d-draft.md`
- Create: `docs/report/experiment-checklist.md`
- Create: `docs/report/figures/.gitkeep`
- Modify: `UPSTREAM.md`

**Interfaces:**
- Consumes: exact launch/check/analysis commands and verified algorithm behavior from Tasks 1-9.
- Produces: user-facing setup/run/troubleshooting instructions, an evidence-backed a-c draft, and a d methodology/results template that refuses unverified numbers.

- [ ] **Step 1: Write README operation sections**

Document repository layout, lab environment activation, device selection, data generation, validation, smoke test, formal reproduction, ablation, PG runs, result transfer, plotting, expected artifacts, resume/rerun behavior, and troubleshooting.

- [ ] **Step 2: Write the a-d draft**

Complete a and b in original prose with equations and strengths/weaknesses; complete c with FedAS-PG motivation, formula, pseudocode, and limitations; write d's environment/method/protocol sections and explicit placeholders that can only be filled from returned run artifacts.

- [ ] **Step 3: Add the laboratory experiment checklist**

Include exact preflight outputs to capture, command order, expected file checks, and which compact result paths to return through Git.

- [ ] **Step 4: Cross-check all commands against dry-run output**

Run every non-training README command that is safe locally or use the manifest dry-run. Correct command drift.

- [ ] **Step 5: Commit Task 10 files**

Stage documentation only.

### Task 11: Final verification and handoff

**Files:**
- Verify: all files created or modified in Tasks 1-10

**Interfaces:**
- Consumes: complete implementation.
- Produces: verified local/static status plus laboratory command handoff.

- [ ] **Step 1: Run the complete project checker**

Run: `bash scripts/check_project.sh`

Expected: exit 0.

- [ ] **Step 2: Inspect Git changes without staging user files**

Run read-only status/diff checks. Confirm root `main.py` and `.idea` remain untouched/uncommitted and no dataset/checkpoint/secret is staged.

- [ ] **Step 3: Perform requirement traceability review**

Map design acceptance criteria and assignment a-d to implementation files, tests, commands, and pending laboratory artifacts. Record any laboratory-only verification honestly.

- [ ] **Step 4: Provide the user with ordered laboratory commands**

Give activation, pull, validation, data generation, smoke, reproduction, ablation, PG, summarization, plotting, and result-return commands, plus expected output locations.

