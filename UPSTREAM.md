# Upstream FedAS Baseline

This project vendors the official FedAS implementation for reproducible course experiments.

- Repository: <https://github.com/xiyuanyang45/FedAS>
- Imported commit: `1a4f5fdb0111a11e92559f6caaa1392e4c181ac1`
- Imported on: 2026-11-23
- Imported directories: `dataset/`, `system/`

## Baseline policy

`FedAS-official` preserves the upstream algorithm and its evaluation semantics. New behavior is routed through explicit project variants so that reproduction results cannot be confused with the proposed modification.

The upstream Parameter Alignment implementation receives the server's model object directly and optimizes its backbone in place while distributing aligned parameters. That behavior is preserved for the official baseline even though an independent client-side copy may be closer to the paper's mathematical description.

## Project deviations

1. Removed the unused `torchviz.make_dot` import from `system/flcore/clients/clientas.py`. It was not used by FedAS and otherwise imposed an undocumented runtime dependency. This does not change training behavior.
2. Added deterministic runtime flags and explicit named PA/CS ablations without changing the `official` mapping.
3. Added `FedASPG` as a separate server subclass. It does not replace the official aggregation path.
4. Made CIFAR-10 partition parameters explicit and isolated cached partitions by their full configuration.
5. Added structured CSV/JSON experiment logging while retaining the upstream HDF5 output.
6. Deferred the optional `opacus` import until differential privacy is enabled. The planned experiments leave DP disabled, so this removes an unnecessary startup dependency without changing their behavior.
7. Stopped the upstream `range(global_rounds + 1)` loop after its terminal evaluation. This removes one unmeasured extra update while preserving every reported round-0-through-round-N metric.
8. Stored HDF5 metrics and checkpoints inside each collision-safe run directory. The upstream post-run HDF5 averaging call was removed; project analysis reads the structured per-run outputs instead.

