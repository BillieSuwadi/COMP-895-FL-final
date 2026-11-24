# FedAS Course Project Design

## Intent

Build a reproducible, single-machine Personalized Federated Learning project around the CVPR 2024 FedAS paper. The project will answer course questions a-d with evidence: a critical paper summary, a detailed algorithm explanation, a concrete algorithm modification, and a repeatable CIFAR-10 simulation with submitted code.

The implementation should favor faithful reproduction and clear evidence over breadth. It will be developed in this repository, synchronized to the laboratory computer through Git, and run in the existing `FL-final` Conda environment on one RTX 4090.

## Goals

1. Preserve a traceable snapshot of the authors' FedAS/PFLlib variant as the experiment baseline.
2. Reproduce a representative CIFAR-10 experiment from the paper using 20 clients, 40 global rounds, 5 local epochs, batch size 16, and learning rate 0.005.
3. Compare FedPer and FedAS and reproduce a focused PA/CS ablation at the paper's `beta=0.1, P=0.6` setting.
4. Implement and evaluate a participation-gap-aware modification, named FedAS-PG.
5. Produce machine-readable metrics, figures, logs, environment metadata, and exact commands for every reported result.
6. Produce an evidence-backed draft for course answers a-d after experiment results are available.
7. Provide a short smoke-test path before expensive experiments are launched.

## Non-goals

- Answer course questions e and f in this phase.
- Reproduce every baseline or every cell in Tables 2 and 3.
- Run CIFAR-100.
- Implement real multi-machine federated learning, networking, distributed data-parallel training, or multi-GPU training.
- Port FedAS to the latest PFLlib release.
- Rewrite the full framework from scratch.
- Claim exact numerical reproduction when the upstream implementation, environment, or random behavior prevents it.
- Treat participation gap as asynchronous update staleness; the simulator is synchronous.

## Constraints

- Written submission deadline: November 30, 2026 at 11:59 PM.
- Presentation: 10-minute talk plus 5 minutes of questions.
- The local repository currently contains only a PyCharm sample `main.py` and has no initial Git commit.
- The laboratory machine has two RTX 4090 GPUs. One GPU is sufficient; GPU 1 is the preferred default when it is less occupied.
- The laboratory environment is Python 3.10 with PyTorch 2.0.1, torchvision 0.15.2, CUDA runtime 11.8, and the supplied scientific Python dependencies.
- The local PyCharm project has no configured interpreter, so full training and authoritative tests must be run on the laboratory machine unless a local interpreter is configured later.
- Code and results move between local and laboratory machines through Git.
- Existing user changes, including the current `main.py` state and `.idea` files, must not be overwritten or committed accidentally.

## Authoritative Assignment Scope

The source is `/Users/billie_suwadi/Documents/NCAT Class/COMP-895-FL/course_files_export/Project_2026.pdf`. It assigns 400 points across questions a-d and the later e-f questions; this phase covers only:

- **a, 50 points:** summarize the paper in the student's own words and state strengths and weaknesses.
- **b, 100 points:** explain how the paper's algorithm works.
- **c, 50 points:** modify the algorithm based on course learning.
- **d, 100 points:** either explain a theorem proof in detail or repeat an experiment from the paper. This project selects experiment repetition, for which code must be submitted.

The assignment specifies typeset or handwritten answers, Blackboard submission, and no email submission. It does not state a page limit, required citation style, required number of experimental repetitions, or a prescribed code archive format. The project will therefore use conventional academic citations, Git-hosted code, and reproducibility artifacts without inventing additional rubric requirements.

## Approaches Considered

### 1. Official-code reproduction first - selected

Import a fixed snapshot of the official FedAS repository, preserve its baseline behavior, and add project-owned configuration, testing, logging, plotting, and the FedAS-PG algorithm beside it.

Trade-offs:

- Best match for course requirement d and fastest path to a defensible reproduction.
- Preserves upstream quirks, so they must be documented and isolated.
- Requires explicit provenance and careful separation between baseline and project changes.

### 2. Clean reimplementation from the paper

Build a compact simulator directly from the paper's equations.

Trade-offs:

- Cleaner and easier to explain.
- Higher risk that data partitioning, evaluation, and update details differ from the authors' experiment, weakening the reproduction claim.

### 3. Port to current PFLlib

Add FedAS to the current PFLlib architecture.

Trade-offs:

- More modern framework and broader support.
- Version drift and adaptation work are too risky for the deadline and can change results.

## Repository Structure

The official layout will be retained at the repository root where practical so its relative imports and file paths continue to work:

```text
COMP-895-FL-final/
├── dataset/                 # upstream data generation plus configurable partitioning
├── system/                  # upstream simulator, FedPer, FedAS, and FedAS-PG
├── configs/                 # named experiment configurations/manifests
├── scripts/                 # smoke, reproduction, ablation, and PG launchers
├── analysis/                # result conversion, summaries, and plots
├── tests/                   # fast unit and integration tests
├── results/                 # generated artifacts; large/raw files ignored selectively
├── docs/
│   ├── report/              # evidence-backed a-d draft
│   └── superpowers/specs/   # design and implementation plans
├── environment-linux.yml
├── requirements-lock.txt
├── README.md
└── UPSTREAM.md              # source URL, commit SHA, provenance, and deviations
```

The current sample `main.py` will not silently become the upstream `system/main.py`. It may later become a documented project entry point only if that reduces user confusion; otherwise it will be removed or replaced only with explicit approval.

## Baseline Preservation

The imported code will come from `https://github.com/xiyuanyang45/FedAS.git` at main-branch commit `1a4f5fdb0111a11e92559f6caaa1392e4c181ac1` (resolved on November 23, 2026). Baseline behavior will remain identifiable as `FedAS-official`.

Project-owned changes to shared upstream code will be limited to:

- configurable dataset generation;
- deterministic seeding and metadata capture;
- removal of unused imports that prevent startup, such as the unused `torchviz` import;
- result logging and safe argument handling;
- compatibility fixes required by the pinned environment, with each fix documented.

Algorithmic changes will use new classes or explicit flags and must not silently change `FedAS-official`.

The upstream PA implementation appears to update the server model object in place while sending aligned parameters to selected clients. Because changing this may alter official results, the reproduction baseline will preserve and document it. A paper-faithful independent-copy PA variant is optional diagnostic work and is not required for a-d.

## Algorithms and Ablations

The project will expose these named variants:

- `FedPer`: the paper's principal model-splitting baseline available in the official repository.
- `FedAS-official`: PA and t-FIM Client Synchronization enabled.
- `FedAS-base`: PA disabled and CS disabled.
- `FedAS-PA`: PA enabled and CS disabled.
- `FedAS-CS`: PA disabled and CS enabled.
- `FedAS-PG`: PA and CS enabled, with participation-gap-aware aggregation.

The implementation will map the official `wo_local` and `wo_global` switches to clear experiment names so the result files cannot be confused.

## FedAS-PG Definition

FedAS-PG modifies only server aggregation. It does not change the CNN, client loss, PA, local epochs, data partition, or t-FIM calculation.

For selected client `i` in round `t`, define its participation gap before updating its history:

```text
gap_i(t) = max(0, t - last_participation_round_i - 1)
```

For a client's first participation, define the gap as zero. This avoids arbitrarily suppressing clients before they have had an opportunity to participate.

Given the client's t-FIM score `alpha_i`, compute:

```text
score_i = alpha_i / (1 + gap_i)^lambda
weight_i = score_i / sum_j(score_j)
```

`lambda >= 0` is configurable. `lambda=0` must reproduce FedAS t-FIM weights within floating-point tolerance. The implementation will guard against non-finite values and a zero score sum, log the fallback, and use a deterministic fallback weighting rule.

The name participation gap is used deliberately. The selected client receives the current global backbone before local training, so this is not asynchronous model-update staleness.

## Data Design

- Dataset: CIFAR-10 only.
- Total clients: 20 for formal experiments.
- Partition: Dirichlet label skew.
- Core concentration: `beta/alpha=0.1` to match the selected paper experiment.
- Partition seed and train/test split seed must be recorded.
- The generator's currently hard-coded Dirichlet value and client count will become explicit command-line parameters.
- Partition outputs will live in parameter-specific directories or carry a manifest so cached data from one beta/client/seed combination cannot be reused accidentally.
- Each generated partition will record client sample counts and per-class histograms. These histograms are the evidence for the actual degree of non-IID behavior.

## Experiment Matrix

### Stage 1: smoke test

- CIFAR-10 or an isolated deterministic subset suitable for fast validation.
- 5 clients.
- 2 global rounds.
- 1 local epoch.
- Run `FedPer`, `FedAS-official`, and `FedAS-PG` far enough to verify data loading, client selection, training, aggregation, evaluation, and artifact writing.

### Stage 2: required paper reproduction

- CIFAR-10.
- `beta=0.1`.
- `P=0.6`.
- 20 clients.
- 40 global rounds.
- 5 local epochs.
- Batch size 16.
- SGD learning rate 0.005.
- Seed 0 for direct alignment with the paper.
- Compare `FedPer` and `FedAS-official` using accuracy versus global round and best/final personalized accuracy.

### Stage 3: required focused ablation

At the same `beta=0.1, P=0.6` setting, run:

- `FedAS-base`;
- `FedAS-PA`;
- `FedAS-CS`;
- `FedAS-official`.

Overlap with Stage 2 must be reused rather than rerun.

### Stage 4: algorithm modification

- Compare `FedAS-official` with `FedAS-PG` at `P=0.2` and `P=0.6`.
- Pilot `lambda` from a small declared set, initially `{0.0, 0.5, 1.0}`.
- Use `lambda=0` primarily as an implementation-equivalence check.
- Select a nonzero lambda using a declared pilot rule, then report the selected value and all pilot results to avoid hidden cherry-picking.

### Optional robustness work

- Repeat core comparisons with two additional seeds and report mean and standard deviation.
- Add `P=1.0` as a sanity condition where participation gaps should remain small.
- Run paper-faithful independent-copy PA as a documented diagnostic.

Optional work begins only after the required artifacts are complete.

## Metrics and Artifacts

Every run will emit:

- a unique run identifier;
- complete resolved configuration;
- Git commit SHA and dirty-tree indicator;
- environment and GPU metadata when available;
- partition manifest and seed;
- selected client IDs per round;
- personalized test accuracy and training loss per round;
- elapsed time per round;
- for FedAS variants: raw t-FIM values and normalized aggregation weights;
- for FedAS-PG: participation gaps, lambda, adjusted scores, and fallback events;
- raw HDF5 where retained for compatibility;
- tidy CSV for analysis;
- JSON summary with final, best, and best-round accuracy.

The primary paper-comparison accuracy is the upstream implementation's sample-count-weighted personalized test accuracy:

```text
weighted_accuracy = sum_i(correct_i) / sum_i(test_samples_i)
```

The project will also record the unweighted macro mean and standard deviation of per-client accuracies as diagnostics. Figures and headline tables must label the metric explicitly; they must not mix weighted and macro values.

Required figures:

1. FedPer versus FedAS accuracy by global round.
2. PA/CS ablation comparison.
3. FedAS versus FedAS-PG under selected online ratios.
4. Optional aggregation-weight or participation-gap diagnostic.

Figures must be generated from saved machine-readable results, not manually entered values.

## Validation Strategy

### Static and unit validation

- Dataset configuration and cache-key tests.
- Aggregation weights are non-negative, finite, and sum to one.
- `lambda=0` FedAS-PG weights match ordinary FedAS FIM weights.
- First participation has gap zero.
- Consecutive participation has gap zero.
- Skipped rounds produce the expected positive gap.
- Personalized heads are not overwritten when only the shared backbone is distributed.
- Algorithm names map to the intended PA/CS switches.

### Integration validation

- A deterministic 5-client, 2-round smoke run completes.
- All expected files are produced and can be loaded by the analysis scripts.
- Two identical smoke runs with the same seed have matching client selection and sufficiently matching metrics.
- Plotting succeeds from stored results without training.

### Scientific validation

- Confirm dataset class histograms match the requested partition configuration.
- Confirm `P=0.6` selects 12 of 20 clients per round unless a documented dropout option changes it.
- Compare reproduced trends with the paper without promising exact accuracy equality.
- Explain deviations using environment, upstream implementation, seed, and data-partition evidence.
- Report unsuccessful or neutral FedAS-PG results honestly; the course asks for a modification, not guaranteed improvement.

## Course Answers a-d

The final a-d draft will contain:

### a. Summary, strengths, and weaknesses

- The two inconsistency problems FedAS targets.
- PA and CS contributions.
- Strengths: interpretable modular design, compatibility with model splitting, robustness target, and modest model scale.
- Weaknesses: common-architecture assumption, extra local passes for PA/FIM, t-FIM numerical sensitivity, ambiguous paper/code details, and limited datasets.

### b. Detailed algorithm explanation

- Shared backbone and personalized head.
- One complete server/client round.
- PA equations and implementation behavior.
- t-FIM computation and aggregation.
- A flowchart tied to the implementation.
- Complexity and communication discussion.

### c. Modification

- Motivation for participation history.
- FedAS-PG equations and pseudocode.
- Why the term participation gap is more accurate than asynchronous staleness.
- Lambda sensitivity and failure modes.
- Experimental comparison with FedAS.

### d. Repeated experiment

- Exact reproduced paper setting.
- Environment and data partition.
- Commands and repository structure.
- Curves and tables generated from run artifacts.
- Comparison with the paper and a careful discussion of deviations.

No numerical claims will be written before the corresponding run artifacts exist.

## Execution and Handoff Workflow

1. Implement and review locally without running unsupported local training commands.
2. Commit a coherent implementation to the project repository.
3. Pull the commit on the laboratory computer.
4. Activate `FL-final` and run the fast validation command.
5. Run the smoke suite.
6. Run required formal experiments on a selected RTX 4090.
7. Commit or otherwise transfer compact result files and logs back through Git; do not commit downloaded CIFAR data or oversized checkpoints.
8. Regenerate figures and the a-d evidence draft from returned results.
9. Verify every reported number against saved artifacts.

Because this agent has no remote shell access to the laboratory machine, the user must execute the provided laboratory commands and return their output/results unless access is provided later.

## Failure Handling

- If the official code fails under the pinned environment, apply the smallest compatibility fix and document it in `UPSTREAM.md`.
- If a formal run is too slow, preserve the 20-client/40-round reproduction first and reduce only optional PG pilots or extra seeds.
- If FIM becomes NaN or infinite, retain the failure log, diagnose before changing the baseline, and apply numerical guards only to explicitly named variants unless a compatibility fix is justified.
- If FedAS-PG does not improve accuracy, report the result and analyze redundancy between participation penalty and t-FIM rather than hiding it.
- If exact paper accuracy is not reached, demonstrate procedural reproduction, trend comparison, and controlled deviations.

## Acceptance Criteria

The a-d phase is complete when:

1. A fresh laboratory checkout can generate the selected CIFAR-10 partition and run the documented smoke test.
2. Required FedPer, FedAS, ablation, and FedAS-PG configurations are executable without manual source edits.
3. Unit and smoke tests pass in the laboratory environment.
4. Required run artifacts and figures are present and traceable to configurations and commits.
5. The a-d draft references only verified experimental results.
6. The README gives exact setup, reproduction, analysis, and troubleshooting commands.
7. Official baseline behavior and all project deviations are clearly distinguished.

## Builder Decisions Left Open

- Exact CLI/config implementation mechanism, provided it remains scriptable and records resolved settings.
- Exact tidy CSV schema and plotting style.
- Exact deterministic fallback rule for invalid PG scores, provided it is tested and logged.
- Whether compact formal HDF5 files or only converted CSV/JSON files are committed.
- Test framework organization and naming.

