# Assessing the Impact of Quantum Noise on Quantum Extreme Learning Machines for Software Testing

This directory contains the experimental code, noise models snapshots, synthetic datasets, and compiled results across three evaluation scenarios:

1. **Noise** (`Noise/`) — Impact of qunatum noise on QELM classification and regression across ideal, test-only noise, train+test noise, and cross-backend transfer settings.
2. **NoiseMitigation** (`NoiseMitigation/`) — Evaluation of Zero-Noise Extrapolation (ZNE) and QLEAR error mitigation on downstream accuracy/MSE.
3. **Uncertainty** (`Uncertainty/`) — Uncertainty quantification (UQ) across noisy and error-mitigated scenarios for each datas.

---

## Quick Installation

An `environment.yml` file (`name: emse_replication`, Python `3.12.13`) is provided in this directory.

### 1. Create and activate the Conda environment

```bash
conda env create -f environment.yml
conda activate emse_replication
```
### 2. Extract the `QlearModel.zip` file and copy both files (qlear_model, qlear_model_lgb) to `NoiseMitigation` and `Uncertainty` folders

### 3. Running the scripts

All experiment scripts use relative paths (`datasetsfull/...`, `noise_model/...`, `result/...`, `best_*_reservoir.pkl`). Run each script from inside its scenario folder:

```bash
cd Noise
python cancer_ideal.py
```

## 1. Noise (`Noise/`)

Evaluates how noise affects QELM performance when noise is absent (ideal), present only at inference (test noise), present during both training and inference (train+test noise), or mismatched between training and test backends (cross-noise).

### Python Files

| File | Description |
| :--- | :--- |
| `model.py` | Defines the `HEEIsingReservoir` and `HEERotationReservoir` circuit builders and Qiskit-to-QURI Parts compilation. |
| `util.py` | Constructs the `sherbrooke`, `torino`, `fez`, and noise models from snapshots; provides density-matrix (`execute`, `execute_process`, `execute_circuit`, `execute_circuit_observable`), shot-sampling (`execute_sampling`), ZNE (`execute_zne`, `execute_zne_poly`), and QLEAR (`execute_qlear`, `get_static_features`, `add_dynamic_features`) execution helpers. |
| `cancer_ideal.py` | Runs 10 random reservoir initializations per architecture on `cancer_registry` under noiseless simulation (`NoiseModel()`), saves iteration accuracies to `result/cancer_ideal.csv`, and stores the best models in `best_cancer_reservoir.pkl`. |
| `orona_ideal.py` | Runs 10 random reservoir initializations per architecture on `orona_data` under noiseless simulation, saves MSEs to `result/orona_ideal.csv`, and stores the best models in `best_orona_reservoir.pkl`. |
| `oslo_city_ideal.py` | Runs 10 random reservoir initializations per architecture on `oslo_city` under noiseless simulation, saves accuracies to `result/oslo_city_ideal.csv`, and stores the best models in `best_oslo_city_reservoir.pkl`. |
| `cancer_test_noise.py` | Evaluates the scenario in which noise (`sherbrooke`, `torino`, `fez`) is only present in testing part of the ML pipeline for 10 runs (`result/cancer_test_noise.csv`). |
| `orona_test_noise.py` | Evaluates the scenario in which noise (`sherbrooke`, `torino`, `fez`) is only present in testing part of the ML pipeline for 10 runs (`result/orona_test_noise.csv`). |
| `oslo_city_test_noise.py` | Evaluates the scenario in which noise (`sherbrooke`, `torino`, `fez`) is only present in testing part of the ML pipeline for 10 runs (`result/oslo_city_test_noise.csv`). |
| `cancer_train_test_noise.py` | Evaluates the scenario in which noise (`sherbrooke`, `torino`, `fez`) is present in both training and testing part of the ML pipeline for 10 runs (`result/cancer_train_test_noise.csv`). |
| `orona_train_test_noise.py` | Evaluates the scenario in which noise (`sherbrooke`, `torino`, `fez`) is present in both training and testing part of the ML pipeline for 10 runs (`result/orona_train_test_noise.csv`). |
| `oslo_city_train_test_noise.py` | Evaluates the scenario in which noise (`sherbrooke`, `torino`, `fez`) is present in both training and testing part of the ML pipeline for 10 runs (`result/oslo_city_train_test_noise.csv`). |
| `cancer_train_test_noise_cross.py` | Cross-backend evaluation on `cancer_registry`: trains on features generated with one noise model and tests on each of the other two backends across 10 runs (`result/cancer_train_test_noise_cross.csv`). |
| `orona_train_test_noise_cross.py` | Cross-backend evaluation on `orona_data` across all distinct `(train_noise_model, test_noise_model)` pairs for 10 runs (`result/orona_train_test_noise_cross.csv`). |
| `oslo_city_train_test_noise_cross.py` | Cross-backend evaluation on `oslo_city` across all distinct `(train_noise_model, test_noise_model)` pairs for 10 runs (`result/oslo_city_train_test_noise_cross.csv`). |

---

## 2. NoiseMitigation (`NoiseMitigation/`)

Evaluates two error mitigation techniques—**Zero-Noise Extrapolation (ZNE)** and **QLEAR** (ML-based learned mitigation)—under both test-only mitigation (ideal training) and train+test mitigation, plus a feature centroid and within-class variance analysis.

### Python Files

| File | Description |
| :--- | :--- |
| `cancer_test_noise_zne.py`, `orona_test_noise_zne.py`, `oslo_city_test_noise_zne.py` | Trains on noiseless features and evaluates on ZNE-mitigated noisy test features (`result/*_test_noise_zne.csv`). |
| `cancer_train_test_noise_zne.py`, `orona_train_test_noise_zne.py`, `oslo_city_train_test_noise_zne.py` | Applies ZNE mitigation to both training and test noisy features (`result/*_train_test_noise_zne.csv`). |
| `cancer_test_noise_qlear.py`, `orona_test_noise_qlear.py`, `oslo_city_test_noise_qlear.py` | Trains on noiseless features and evaluates on QLEAR-mitigated noisy test features (`result/*_test_noise_qlear.csv`). |
| `cancer_train_test_noise_qlear.py`, `orona_train_test_noise_qlear.py`, `oslo_city_train_test_noise_qlear.py` | Applies QLEAR mitigation to both training and test noisy features (`result/*_train_test_noise_qlear.csv`). |
| `cancer_centroid.py`, `oslo_city_centroid.py` | Computes per-class feature means and within-class variances for `Ideal`, `ZNE`, and `Qlear` across all backends, saving `*_all_features_detailed.csv`, `*_paper_summary_statistics.csv`, and `*_global_v_within.csv`. |

*(Analysis notebooks `Result compilation 2.ipynb` and `centroid_distance.ipynb` are also included in `NoiseMitigation/`.)*

## 3. Uncertainty (`Uncertainty/`)

Quantifies predictive uncertainty and across 7 scenarios (`Ideal`, `Test Noise [TN]`, `Train+Test Noise [TTN]`, `Test ZNE [TZ]`, `Train+Test ZNE [TTZ]`, `Test QLEAR [TQ]`, and `Train+Test QLEAR [TTQ]`) on all 3 noise models (`sherbrooke`, `torino`, `fez`).

### Python Files

| File | Description |
| :--- | :--- |
| `cancer_uncertainity.py` | Runs the 7 uncertainty configurations on `cancer_registry`, saves `.pkl` prediction runs, computes Brier Score, Log Loss, ECE, and MCE (`result/cancer_registry_*_metrics.csv`), and generates calibration/histogram SVGs (`*_calibration.svg`). |
| `oslo_city_uncertainity.py` | Runs the same 7-scenario uncertainty calibration and PR-curve pipeline on `oslo_city` (`result/oslo_city_*_metrics.csv` and corresponding calibration SVGs). |
| `cancer_encoder_sweep.py` | Sweeps qubit counts `[3, 4, 5, 6, 7, 8]` on `cancer_registry` (`HEEIsingReservoir`) comparing `Ideal` vs `Train+Test ZNE` (`sherbrooke`), saving sweep `.pkl` files (`result/encoder_sweep_cancer_registry_*.pkl`). |
| `orona_bootstrap.py` | Performs classical bootstrap resampling based uncertainty quantification for `orona dataset` (`result/orona_*_bootstrap*.csv`). Evaluates UQ metrics via `uncertainty_toolbox`, outputting `result/orona_*_metrics_bootstrap.csv`. |
| `orona_ensemble.py` | Uses ensembles of independent random reservoir initializations instead of bootstrapping across all 7 scenarios, saving `result/orona_*_ensembles*.csv`, and `result/orona_*_metrics_ensembles.csv`.|
