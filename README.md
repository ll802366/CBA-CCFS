# CBA-CCFS: Code and Feature-Mask Snapshot

This repository accompanies *Class-conditional cluster consensus feature selection for network intrusion detection* (Guangfu Wu, Xin Li, and Ganghua Ye).

## Contents

- `scripts/` — Frozen implementation of CBA-CCFS, the local 15-feature RF/XGBoost TreeSHAP baseline adaptation, matched-cohort selection, independent verification scripts, and companion helper modules (12 Python files).
- `masks/` — Selected 15-feature masks, cross-seed Jaccard overlap, per-domain summaries, and cross-seed detection variability across seeds 42, 1024, and 2025 in all seven development-validation domains (4 CSV files).
- `requirements.txt` — Software versions from the benchmark environment (64-bit Windows, Python 3.12/3.13).

## Datasets and Execution Scope

Raw network traffic, processed flow matrices, and sealed confirmation splits are not redistributed here. Upstream datasets must be obtained under their original licenses:

- **CICIDS2017**: [UNB CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) with repair procedures from [Engelen et al. (2021)](https://doi.org/10.1109/SPW53761.2021.00009) and [Liu et al. (2022)](https://doi.org/10.1109/CNS56114.2022.9947235).
- **AIT-NDS v2**: [Zenodo (CC BY 4.0)](https://doi.org/10.5281/zenodo.13168643).

This snapshot supports source inspection and feature-mask review. Full end-to-end re-execution also requires the upstream flow datasets, historical experiment modules, and intermediate benchmark artifacts.

## License

Released source code is licensed under the MIT License (see `LICENSE`). Upstream datasets retain their original licenses.
