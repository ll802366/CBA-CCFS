# CBA-CCFS: Code and Feature-Mask Release

This repository accompanies *Class-conditional cluster consensus feature selection for network intrusion detection* (Guangfu Wu, Xin Li, Daojing He, Sammy Chan, and Ganghua Ye).

## Repository Structure

### `scripts/` (12 Python files)

| File | Role |
| --- | --- |
| `oof_gini_attribution.py` | Class-balanced out-of-fold Gini separation and tree-routing primitives |
| `cba_ccfs_core_selector.py` | Core CBA-CCFS class-conditional clustering and sampling utilities |
| `shap15_baseline.py` | Local 15-feature binary RF/XGBoost TreeSHAP baseline adaptation (`SHAP-15`) |
| `cicids_protocol_contract.py` | Repaired CICIDS2017 split definitions and calibration contracts |
| `cicids_runtime_support.py` | Runtime I/O and checkpoint utilities for CICIDS2017 |
| `ait_protocol_contract.py` | AIT-NDS v2 evaluation protocol and checkpoint contracts |
| `ait_training_and_clustering.py` | AIT-NDS v2 class-conditional clustering, OOF routing, and CBA-CCFS selection |
| `matched_cohort_common.py` | Shared contracts and score replay for matched-cohort comparisons |
| `matched_cohort_selector.py` | Six-domain matched-supervised-cohort CBA-CCFS selector |
| `ait_main_protocol_contract.py` | AIT Main domain data roles and calibration contracts |
| `run_ait_main_benchmark.py` | Runner for the AIT Main symmetric comparison (`CBA-CCFS` vs. `SHAP-15`) |
| `verify_ait_main_metrics.py` | Independent zero-`scikit-learn` metric verifier for AIT Main |

### `masks/` (4 CSV files)

- `seed_masks.csv` — Selected 15-feature index and name lists across seeds 42, 1024, and 2025 in all seven domains.
- `seed_pair_mask_overlap.csv` — Pairwise cross-seed Jaccard overlap and difference sets.
- `domain_mask_summary.csv` — Per-domain Jaccard means and three-seed feature intersections.
- `detection_seed_variability.csv` — Cross-seed detection metrics and sample standard deviations across classifiers and operating points.

### Environment

`requirements.txt` records the Python package versions from the benchmark environment (64-bit Windows, Python 3.12/3.13).

## Datasets and Execution Scope

Raw network traffic, processed flow matrices, and sealed confirmation splits are not redistributed here. Upstream datasets must be obtained under their original licenses:

- **CICIDS2017**: [UNB CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) with repair procedures from [Engelen et al. (2021)](https://doi.org/10.1109/SPW53761.2021.00009) and [Liu et al. (2022)](https://doi.org/10.1109/CNS56114.2022.9947235).
- **AIT-NDS v2**: [Zenodo (CC BY 4.0)](https://doi.org/10.5281/zenodo.13168643).

This repository supports source inspection and feature-mask review. Full end-to-end re-execution also requires the upstream flow datasets, historical experiment modules, and intermediate benchmark artifacts.

## License

Released source code is licensed under the MIT License (see `LICENSE`). Upstream datasets retain their original licenses.
