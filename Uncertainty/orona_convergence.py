import os
os.environ["OMP_NUM_THREADS"] = "1"

import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
import uncertainty_toolbox as uct
from quri_parts.core.operator import pauli_label

from orona_bootstrap import extract_features, fast_bootstrap_inference
from orona_ensemble import single_ensemble_iteration


def compute_crps(mean, std, y_true):
    """Fast Gaussian CRPS matching uct.get_all_metrics()['scoring_rule']['crps']."""
    safe_std = np.maximum(std, 1e-12)  # Guard against zero variance at very small k
    if hasattr(uct, "crps_gaussian"):
        return uct.crps_gaussian(mean, safe_std, y_true)
    return uct.metrics_scoring_rule.crps_gaussian(mean, safe_std, y_true)


def evaluate_convergence_curve(y_preds, y_true, step_sizes, n_permutations=30, seed=42):
    """
    Subsamples subsets of size k from y_preds (shape: [N_max, N_test]) across
    multiple random permutations to estimate mean CRPS and Monte Carlo SD.
    """
    rng = np.random.default_rng(seed)
    n_max = y_preds.shape[0]
    records = []

    for k in step_sizes:
        if k > n_max:
            continue
        crps_vals = []
        for _ in range(n_permutations):
            idx = rng.choice(n_max, size=k, replace=False)
            sub_preds = y_preds[idx]
            mean_k = np.mean(sub_preds, axis=0)
            std_k = np.std(sub_preds, axis=0)
            crps_vals.append(compute_crps(mean_k, std_k, y_true))

        records.append({
            "k": k,
            "crps_mean": float(np.mean(crps_vals)),
            "crps_std": float(np.std(crps_vals)),
        })
    return pd.DataFrame(records)


if __name__ == "__main__":
    os.makedirs("result/convergence", exist_ok=True)

    # Load dataset
    X_train = np.load("datasetsfull/orona_data/XTRAIN.npy", allow_pickle=True)
    X_test = np.load("datasetsfull/orona_data/XTEST.npy", allow_pickle=True)
    y_train = np.asarray(np.load("datasetsfull/orona_data/YTRAIN.npy", allow_pickle=True),dtype=np.float64,).ravel()
    y_test = np.asarray(np.load("datasetsfull/orona_data/YTEST.npy", allow_pickle=True),dtype=np.float64,).ravel()


    qubits = X_train.shape[1]
    observables = [pauli_label(f"{op}{i}") for op in ["Z", "X", "Y"] for i in range(qubits)]

    with open("best_orona_reservoir.pkl", "rb") as f:
        reservoir_dict = pickle.load(f)

    # Representative scenarios covering low-variance (ideal) and noisy/mitigated regimes
    boot_scenarios = [
        ("Ideal", "process", "process", None, None),
        ("TN_Sherbrooke", "process", "process", None, "sherbrooke"),
        ("TZ_Sherbrooke", "process", "zne_poly", None, "sherbrooke"),
    ]
    ens_scenarios = [
        ("Ideal", "process", "process", None, None),
        ("TN_Sherbrooke", "process", "process", None, "sherbrooke"),
    ]

    max_boot = 250
    boot_steps = [10, 25, 50, 75, 100, 125, 150, 200, 250]

    max_ens = 60
    ens_steps = [5, 10, 15, 20, 25, 30, 40, 50, 60]

    all_rows = []

    # 1. Bootstrap Convergence (one-time feature extraction per scenario)
    for model_key, model in reservoir_dict.items():
        for scen_name, tr_m, te_m, tr_n, te_n in boot_scenarios:
            print(f"[Bootstrap] {model_key} - {scen_name}")
            F_train = extract_features(X_train, model, observables, tr_n, method=tr_m)
            F_test = extract_features(X_test, model, observables, te_n, method=te_m)

            y_preds = fast_bootstrap_inference(F_train, y_train, F_test, n_bootstrap=max_boot)
            np.save(f"result/convergence/boot_preds_{model_key}_{scen_name}.npy", y_preds)

            df_curve = evaluate_convergence_curve(y_preds, y_test, boot_steps)
            df_curve["method"] = "Bootstrap"
            df_curve["model"] = model_key
            df_curve["scenario"] = scen_name
            all_rows.append(df_curve)

    # 2. Ensemble Convergence
    for classname in ["HEEIsingReservoir", "HEERotationReservoir"]:
        for scen_name, tr_m, te_m, tr_n, te_n in ens_scenarios:
            print(f"[Ensemble] {classname} - {scen_name}")
            y_preds = np.array(
                Parallel(n_jobs=-1, backend="loky")(
                    delayed(single_ensemble_iteration)(
                        X_train, y_train, X_test, classname, observables,
                        tr_m, te_m, tr_n, te_n
                    )
                    for _ in range(max_ens)
                )
            )
            np.save(f"result/convergence/ens_preds_{classname}_{scen_name}.npy", y_preds)

            df_curve = evaluate_convergence_curve(y_preds, y_test, ens_steps)
            df_curve["method"] = "Ensemble"
            df_curve["model"] = classname
            df_curve["scenario"] = scen_name
            all_rows.append(df_curve)

    df_all = pd.concat(all_rows, ignore_index=True)
    df_all.to_csv("result/convergence/crps_convergence_summary.csv", index=False)

    # 3. Two-panel diagnostic plot (Bootstrap vs. Ensemble)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for ax, (method_name, chosen_k) in zip(axes, [("Bootstrap", 100), ("Ensemble", 30)]):
        sub = df_all[df_all["method"] == method_name]
        for (model_name, scen_name), grp in sub.groupby(["model", "scenario"]):
            label = f"{model_name.replace('Reservoir', '')} ({scen_name})"
            ax.plot(grp["k"], grp["crps_mean"], marker="o", markersize=4, label=label)
            ax.fill_between(
                grp["k"],
                grp["crps_mean"] - grp["crps_std"],
                grp["crps_mean"] + grp["crps_std"],
                alpha=0.18,
            )
        ax.axvline(chosen_k, color="black", linestyle="--", linewidth=1.2, label=f"Paper setting (k={chosen_k})")
        ax.set_title(f"{method_name} CRPS Convergence")
        ax.set_xlabel(f"Number of {method_name} Members (k)")
        ax.set_ylabel("CRPS")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize="x-small", loc="best")

    plt.tight_layout()
    plt.savefig("result/convergence/crps_convergence.svg", format="svg", bbox_inches="tight")
    plt.close()
    print("Saved summary CSV and plot to result/convergence/")