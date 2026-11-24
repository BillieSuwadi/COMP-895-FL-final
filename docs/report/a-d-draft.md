# COMP 895 Project Answers a–d — FedAS

> Status: implementation-complete draft. Replace every bracketed evidence placeholder only after the laboratory runs finish. Do not report invented or manually copied numbers.

## a. Paper summary, strengths, and weaknesses

The FedAS paper studies personalized federated learning (PFL) when clients do not participate uniformly. Each client model is split into a shared feature extractor, or backbone, and a private prediction head. The server aggregates only the shared backbone, while each client retains a head adapted to its own non-IID data.

The paper identifies two related consistency problems. First, a newly received global backbone may not produce features that remain compatible with a client's personalized head. Second, updates from clients with different participation and optimization histories should not necessarily have equal influence at the server. FedAS addresses these problems using two modules. Parameter Alignment (PA) aligns a received backbone with representations produced by the client's previous local backbone before ordinary local training. Client Synchronization (CS) estimates a trace of the Fisher Information Matrix (t-FIM) and uses that score in server aggregation.

The approach has several strengths. Its two modules have clear roles and can be ablated independently. It is compatible with the common backbone/head form of PFL, and the official implementation can be evaluated in a single-machine simulation. The t-FIM aggregation rule also provides an interpretable signal tied to parameter sensitivity instead of treating all selected updates identically.

Its limitations are equally important. PA and t-FIM both require additional passes over local data, increasing computation beyond ordinary local training. The method assumes a compatible shared architecture at every client. A raw gradient-squared trace can be sensitive to loss scale, data volume, and numerical problems. The official implementation also evaluates FIM for clients that were not selected in a round, which makes low-participation simulations more expensive than their communication pattern suggests. Finally, the empirical evidence is limited to the datasets, partitions, and simulator behavior studied by the paper; it does not establish real distributed-system performance.

## b. How the algorithm works

For client `i`, write the model as

```text
W_i = (theta, omega_i),
```

where `theta` is the shared backbone and `omega_i` is client `i`'s private head. In global round `t`, the server selects a subset of clients and sends the current backbone. The head is never averaged.

### Parameter Alignment

Let `theta_i^(t-1)` denote the client's previous local backbone and `theta^t` the new server backbone. The client first computes a target representation from its previous backbone and local data:

```text
H_i = f(theta_i^(t-1), D_i).
```

It then adjusts the received backbone to reduce representation mismatch, using an objective of the form

```text
L_PA = ||f(theta^t, D_i) - H_i||_2^2.
```

The aligned backbone is paired with the unchanged personalized head, after which the client performs the ordinary supervised local epochs. In the pinned official code, this is implemented in `clientAS.set_parameters`; the server model object is optimized in place during distribution. This project preserves that behavior for `FedAS-official` and records it as an implementation detail rather than silently changing the baseline.

### t-FIM Client Synchronization

After local training, a client calculates gradients of negative log likelihood over its local batches. Summing the squared gradient elements gives the trace-style Fisher score

```text
alpha_i = sum_k (gradient_k)^2.
```

For ordinary FedAS CS, selected-client scores are normalized and used as server weights:

```text
w_i = alpha_i / sum_j(alpha_j),
theta^(t+1) = sum_i w_i theta_i^t.
```

The implementation aggregates shared model parameters; each personalized head stays local. The next round repeats client selection, evaluation, PA, local training, FIM measurement, upload, and aggregation. The experiment logger saves selected client IDs and the actual weights so the explanation can be checked against run artifacts.

### Ablation mapping

```text
FedAS-base      = no PA + sample-count aggregation
FedAS-PA        = PA + sample-count aggregation
FedAS-CS        = no PA + t-FIM aggregation
FedAS-official  = PA + t-FIM aggregation
```

Communication remains dominated by sending and receiving the shared backbone. Computation grows because PA and FIM measurement introduce extra local forward/backward work. In the official simulation, FIM is computed for every client each round, including clients that were not selected for local optimization.

## c. Proposed modification: FedAS-PG

The modification asks whether t-FIM alone captures participation history. A client can have a large FIM score even when it has skipped several communication rounds. FedAS-PG therefore discounts the FIM score according to the number of complete rounds since that client's previous participation:

```text
gap_i(t) = max(0, t - last_i - 1)
score_i  = alpha_i / (1 + gap_i(t))^lambda
w_i      = score_i / sum_j(score_j),   lambda >= 0.
```

The first participation and consecutive participation both have gap zero. `lambda=0` exactly reduces to FIM normalization and is used as an implementation-equivalence check. Positive lambda values increasingly reduce the influence of clients with larger gaps. If scores are non-finite or sum to zero, the implementation records a fallback reason and uses normalized sample-count weights, or uniform weights if no valid fallback exists.

This quantity is called participation gap rather than asynchronous staleness. The simulator is synchronous, and a selected client receives the current backbone before it trains; its uploaded parameters are not an old update computed several rounds earlier. The gap is instead a controlled proxy for discontinuous participation history.

The planned pilot evaluates `lambda ∈ {0, 0.5, 1.0}` under `P ∈ {0.2, 0.6}`. All pilot values will be reported, including neutral or negative results. A possible failure mode is double-penalization: t-FIM may already reflect insufficient local optimization, so the extra gap factor can suppress useful heterogeneous clients too strongly.

## d. Repeated experiment

### Reproduction protocol

- Dataset: CIFAR-10.
- Clients: 20.
- Partition: Dirichlet label skew, `alpha/beta=0.1`, unbalanced, seed 0.
- Train/test split: 0.75/0.25 per client.
- Model: official six-layer-style CNN split into backbone and personalized linear head.
- Global rounds: 40.
- Local epochs: 5.
- Batch size: 16.
- Optimizer learning rate: 0.005.
- Participation ratio: `P=0.6` (12 clients selected per round).
- Primary metric: sample-count-weighted personalized test accuracy.
- Diagnostic metrics: macro per-client accuracy, per-client standard deviation, training loss, t-FIM, and aggregation weights.

The environment is Python 3.10, PyTorch 2.0.1 with CUDA 11.8 runtime, and an NVIDIA RTX 4090. The official source is pinned to commit `1a4f5fdb0111a11e92559f6caaa1392e4c181ac1`; project deviations are listed in `UPSTREAM.md`.

### Commands

```bash
conda activate FL-final
PYTHON_BIN="$(command -v python)" bash scripts/check_project.sh
bash scripts/generate_cifar10.sh formal
bash scripts/run_reproduction.sh
bash scripts/run_ablation.sh
python analysis/summarize_results.py results --output results/summary.csv --allow-mixed
python analysis/plot_results.py results/reproduction --output-dir results/figures/reproduction
python analysis/plot_results.py results/ablation --output-dir results/figures/ablation
```

### Results to insert from artifacts

| Run | Final weighted accuracy | Best weighted accuracy | Best round |
|---|---:|---:|---:|
| FedPer | `[summary.json]` | `[summary.json]` | `[summary.json]` |
| FedAS-official | `[summary.json]` | `[summary.json]` | `[summary.json]` |
| FedAS-base | `[summary.json]` | `[summary.json]` | `[summary.json]` |
| FedAS-PA | `[summary.json]` | `[summary.json]` | `[summary.json]` |
| FedAS-CS | `[summary.json]` | `[summary.json]` | `[summary.json]` |

Insert the generated reproduction and ablation figures here, then discuss whether the direction of the comparison agrees with the paper. Exact equality is not expected automatically because the environment, random state, cached partition, and ambiguities in paper/code behavior can change numerical values. Any deviation must be explained using `config.json`, the data manifest, selected-client logs, and the pinned implementation—not by changing parameters after seeing results.

### Evidence checklist before submission

- Confirm the run's `config.json` shows 20 clients, `P=0.6`, 40 rounds, 5 local epochs, seed 0, and the expected algorithm variant.
- Confirm each selected-client list contains 12 distinct IDs.
- Interpret a round's selected-client list as the clients that produced the model evaluated in that row; the initial round has an empty list.
- Confirm figures were generated from `round_metrics.csv` rather than manually entered values.
- Confirm all table values match `summary.json` or `results/summary.csv`.
- Record failed runs or numerical fallback events if any occur.
- State clearly that this is a single-machine FL simulation, not a 20-node deployment.
