import os
# Prevent thread thrashing if your quantum simulator (like Qulacs) uses OpenMP
os.environ["OMP_NUM_THREADS"] = "1"

import matplotlib.cm
import matplotlib.pyplot as plt
import matplotlib

# Patch for mmu compatibility with Matplotlib 3.9+ (handling the 'lut' argument)
if not hasattr(matplotlib.cm, 'get_cmap'):
    def _mock_get_cmap(name, lut=None):
        # Fetch the colormap from the new registry
        cmap = matplotlib.colormaps[name]
        # If mmu passes a second argument (lut), resample the colormap
        if lut is not None:
            return cmap.resampled(lut)
        return cmap
    
    matplotlib.cm.get_cmap = _mock_get_cmap
    plt.get_cmap = _mock_get_cmap

import pickle
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.calibration import calibration_curve, CalibrationDisplay
from joblib import Parallel, delayed
from tqdm.auto import tqdm
import mmu
from quri_parts.core.operator import pauli_label
import util as U

# -------------------------------------------------------------------
# 1. PARALLELIZED EXECUTION LOGIC
# -------------------------------------------------------------------
def extract_features_parallel(X, exec_func, model, observables, noise_model, n_jobs=-1, **kwargs):
    """Uses joblib to parallelize quantum circuit execution across the dataset."""
    results = Parallel(n_jobs=n_jobs)(
        delayed(exec_func)(x, model, observables, noise_model, **kwargs) for x in X
    )
    return np.array(results)

def linear_model_fit(X, y, model, observables, noise_model, exec_func=U.execute_process, n_jobs=-1, **kwargs):
    data = extract_features_parallel(X, exec_func, model, observables, noise_model, n_jobs, **kwargs)
    log = LogisticRegression()
    log.fit(data, y)
    return log

def linear_model_predict(X, regression, model, observables, noise_model, exec_func=U.execute_process, n_jobs=-1, **kwargs):
    data = extract_features_parallel(X, exec_func, model, observables, noise_model, n_jobs, **kwargs)
    return regression.predict_proba(data)[:, 1]

# -------------------------------------------------------------------
# 2. GENERALIZED UNCERTAINTY RUNNER
# -------------------------------------------------------------------
def run_uncertainty_experiment(
    X_train, y_train, X_test, y_test, observables, reservoir_dict, 
    exec_func_train, exec_func_test, noise_names, 
    train_noise_enabled, test_noise_enabled, suffix, n_bootstrap=1000, n_jobs=-1
):
    """Generalized function to run bootstrap uncertainty calculations to avoid repetitive code."""
    for name in tqdm(noise_names, desc=f"Scenarios ({suffix})"):
        train_noise = name if train_noise_enabled else None
        test_noise = name if test_noise_enabled else None
        
        # If both are None, we only need to run 'ideal' once, not for every noise name
        if train_noise is None and test_noise is None:
            name_label = "ideal"
        else:
            name_label = name

        for model_key, model in reservoir_dict.items():
            n_test = X_test.shape[0]
            y_preds = np.zeros((n_bootstrap, n_test))
            y_act = np.zeros((n_bootstrap, n_test))

            for i in tqdm(range(n_bootstrap), desc=f"Bootstrap {model_key} {name_label}", leave=False):
                # Standard bootstrap resamples with replacement. Note: Previous code didn't actually resample.
                # If you want standard bootstrap: indices = np.random.choice(len(X_train), len(X_train), replace=True)
                # But preserving your original logic where X_bs = X_train:
                X_bs, y_bs = X_train, y_train 

                log = linear_model_fit(X_bs, y_bs, model, observables, train_noise, exec_func=exec_func_train, n_jobs=n_jobs)
                y_preds[i] = linear_model_predict(X_test, log, model, observables, test_noise, exec_func=exec_func_test, n_jobs=n_jobs)
                y_act[i] = y_test

            result = {"runs": y_preds, "ground_truth": y_act}
            filename = f"result/cancer_registry_{model_key}_{name_label}_bootstrap{suffix}.pkl"
            with open(filename, "wb") as outfile:
                pickle.dump(result, outfile)
                
        # Break early if ideal to prevent running ideal 3 times
        if train_noise is None and test_noise is None:
            break

# -------------------------------------------------------------------
# 3. METRICS AND PLOTTING IMPROVEMENTS
# -------------------------------------------------------------------
def compute_uq_metrics(y_true, y_prob, n_bins=10):
    brier = brier_score_loss(y_true, y_prob)
    logloss = log_loss(y_true, y_prob)
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy='uniform')

    bin_size = 1.0 / n_bins
    ece, mce = 0.0, 0.0
    for i in range(n_bins):
        mask = (y_prob >= i * bin_size) & (y_prob < (i + 1) * bin_size)
        if np.sum(mask) > 0:
            acc = np.mean(y_true[mask])
            conf = np.mean(y_prob[mask])
            gap = np.abs(acc - conf)
            ece += gap * np.sum(mask) / len(y_true)
            mce = max(mce, gap)

    return {
        'Brier Score': brier,
        'Log Loss': logloss,
        'ECE': ece,
        'MCE': mce
    }, (prob_true, prob_pred)

def plot_combined_scenario_graphs(scenario, title):
    """Combines Calibration on the left and a 2x2 Histogram grid on the right."""
    fig = plt.figure(figsize=(15, 5))  # Slightly wider for 3 columns
    gs = GridSpec(2, 3, width_ratios=[2, 1, 1])
    colors = plt.cm.tab10.colors 

    ax_cal = fig.add_subplot(gs[:, 0])  # Left column, spanning both rows
    ax_cal.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
    
    for i, (name, y_prob, y_test) in enumerate(scenario):
        display = CalibrationDisplay.from_predictions(
            y_test, y_prob, n_bins=10, name=name, ax=ax_cal, color=colors[i % len(colors)]
        )
        
        # Place histograms in the 2x2 grid (columns 1 and 2)
        row = i // 2
        col = (i % 2) + 1
        ax_hist = fig.add_subplot(gs[row, col])
        ax_hist.hist(display.y_prob, range=(0, 1), bins=10, color=colors[i % len(colors)], edgecolor='black')
        ax_hist.set_title(name, fontsize=10, fontweight='bold')
        
        if row == 1:
            ax_hist.set_xlabel("Mean predicted prob")
        if col == 1:
            ax_hist.set_ylabel("Count")

    ax_cal.set_title(title, fontweight='bold', size=12)
    ax_cal.legend(loc="upper left",framealpha=0.5)
    ax_cal.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(f"result/{title.replace(' ', '_')}_calibration.svg", bbox_inches="tight")
    #plt.show()

def plot_precision_recall_curve_scenario(scenario, title):
    fig, axes = plt.subplots(1, len(scenario), figsize=(6 * len(scenario), 6), sharey=True)
    if len(scenario) == 1:
        axes = [axes]
    
    colors = ["Blues", "Reds", "Greens", "Oranges", "Purples", "Greys"]
    
    for i, (name, y_score, y_test) in enumerate(scenario):
        pr_err = mmu.PRU.from_scores(y_test, y_score, threshold=0.5)
        ax = pr_err.plot(ax=axes[i], cmap=colors[i % len(colors)])
        axes[i].set_title(f"PR Curve: {name}", fontweight='bold')

    plt.suptitle(title, fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"result/{title.replace(' ', '_')}_PR.svg", bbox_inches="tight")
    #plt.show()

# -------------------------------------------------------------------
# 4. MAIN EXECUTION
# -------------------------------------------------------------------
if __name__ == '__main__':
    # Data Loading (Done once)
    base_path = "./datasetsfull/cancer_registry/"
    X_train = np.load(f"{base_path}XTRAIN.npy", allow_pickle=True)
    X_test = np.load(f"{base_path}XTEST.npy", allow_pickle=True)
    y_train = np.load(f"{base_path}YTRAIN.npy", allow_pickle=True)
    y_test = np.load(f"{base_path}YTEST.npy", allow_pickle=True)
    qubits = X_train.shape[1]

    observables = [pauli_label(f"{op}{i}") for op in ["Z", "X", "Y"] for i in range(qubits)]

    with open("best_cancer_reservoir.pkl", "rb") as outfile:
        reservoir_dict = pickle.load(outfile)

    noise_names = ["sherbrooke", "torino", "fez"]
    n_boot = 1  # Change to 1000 for full run
    
    # # # 1. Ideal
    # run_uncertainty_experiment(X_train, y_train, X_test, y_test, observables, reservoir_dict, 
    #                            U.execute_process, U.execute_process, [None], False, False, "", n_bootstrap=n_boot)
    # # 2. Test Noise
    # run_uncertainty_experiment(X_train, y_train, X_test, y_test, observables, reservoir_dict, 
    #                            U.execute_process, U.execute_process, noise_names, False, True, "_test", n_bootstrap=n_boot)
    # # 3. Train Test Noise
    # run_uncertainty_experiment(X_train, y_train, X_test, y_test, observables, reservoir_dict, 
    #                            U.execute_process, U.execute_process, noise_names, True, True, "_traintest", n_bootstrap=n_boot)
    # # 4. Test ZNE
    # run_uncertainty_experiment(X_train, y_train, X_test, y_test, observables, reservoir_dict, 
    #                            U.execute_process, U.execute_zne_poly, noise_names, False, True, "_testzne", n_bootstrap=n_boot)
    # # 5. Train Test ZNE
    # run_uncertainty_experiment(X_train, y_train, X_test, y_test, observables, reservoir_dict, 
    #                            U.execute_zne_poly, U.execute_zne_poly, noise_names, True, True, "_traintestzne", n_bootstrap=n_boot)
    # # 6. Test QLEAR
    # run_uncertainty_experiment(X_train, y_train, X_test, y_test, observables, reservoir_dict, 
    #                            U.execute_process, U.execute_qlear, noise_names, False, True, "_testqlear", n_bootstrap=n_boot)
    # # 7. Train Test QLEAR
    # run_uncertainty_experiment(X_train, y_train, X_test, y_test, observables, reservoir_dict, 
    #                            U.execute_qlear, U.execute_qlear, noise_names, True, True, "_traintestqlear", n_bootstrap=n_boot)

    # Metrics and Plotting Execution
    def readpickle(file):
        with open(file, "rb") as infile:
            return pickle.load(infile)

    for model_key in reservoir_dict.keys():
        all_metrics_data = {}
        
        # Define Scenario configurations dynamically
        scenarios_configs = {
            "Cancer Registry Ideal vs Test Noise": [
                (f"{model_key}_Ideal", f"result/cancer_registry_{model_key}_ideal_bootstrap.pkl"),
                (f"{model_key}_TN_Sherbrooke", f"result/cancer_registry_{model_key}_sherbrooke_bootstrap_test.pkl"),
                (f"{model_key}_TN_Torino", f"result/cancer_registry_{model_key}_torino_bootstrap_test.pkl"),
                (f"{model_key}_TN_Fez", f"result/cancer_registry_{model_key}_fez_bootstrap_test.pkl")
            ],
            "Cancer Registry Ideal vs Train Test Noise": [
                (f"{model_key}_Ideal", f"result/cancer_registry_{model_key}_ideal_bootstrap.pkl"),
                (f"{model_key}_TTN_Sherbrooke", f"result/cancer_registry_{model_key}_sherbrooke_bootstrap_traintest.pkl"),
                (f"{model_key}_TTN_Torino", f"result/cancer_registry_{model_key}_torino_bootstrap_traintest.pkl"),
                (f"{model_key}_TTN_Fez", f"result/cancer_registry_{model_key}_fez_bootstrap_traintest.pkl")
            ],
            "Cancer Registry Ideal vs Test ZNE": [
                (f"{model_key}_Ideal", f"result/cancer_registry_{model_key}_ideal_bootstrap.pkl"),
                (f"{model_key}_TZ_Sherbrooke", f"result/cancer_registry_{model_key}_sherbrooke_bootstrap_testzne.pkl"),
                (f"{model_key}_TZ_Torino", f"result/cancer_registry_{model_key}_torino_bootstrap_testzne.pkl"),
                (f"{model_key}_TZ_Fez", f"result/cancer_registry_{model_key}_fez_bootstrap_testzne.pkl")
            ],
            "Cancer Registry Ideal vs Train Test ZNE": [
                (f"{model_key}_Ideal", f"result/cancer_registry_{model_key}_ideal_bootstrap.pkl"),
                (f"{model_key}_TTZ_Sherbrooke", f"result/cancer_registry_{model_key}_sherbrooke_bootstrap_traintestzne.pkl"),
                (f"{model_key}_TTZ_Torino", f"result/cancer_registry_{model_key}_torino_bootstrap_traintestzne.pkl"),
                (f"{model_key}_TTZ_Fez", f"result/cancer_registry_{model_key}_fez_bootstrap_traintestzne.pkl")
            ],
            "Cancer Registry Ideal vs Test QLEAR": [
                (f"{model_key}_Ideal", f"result/cancer_registry_{model_key}_ideal_bootstrap.pkl"),
                (f"{model_key}_TQ_Sherbrooke", f"result/cancer_registry_{model_key}_sherbrooke_bootstrap_testqlear.pkl"),
                (f"{model_key}_TQ_Torino", f"result/cancer_registry_{model_key}_torino_bootstrap_testqlear.pkl"),
                (f"{model_key}_TQ_Fez", f"result/cancer_registry_{model_key}_fez_bootstrap_testqlear.pkl")
            ],
            "Cancer Registry Ideal vs Train Test QLEAR": [
                (f"{model_key}_Ideal", f"result/cancer_registry_{model_key}_ideal_bootstrap.pkl"),
                (f"{model_key}_TTQ_Sherbrooke", f"result/cancer_registry_{model_key}_sherbrooke_bootstrap_traintestqlear.pkl"),
                (f"{model_key}_TTQ_Torino", f"result/cancer_registry_{model_key}_torino_bootstrap_traintestqlear.pkl"),
                (f"{model_key}_TTQ_Fez", f"result/cancer_registry_{model_key}_fez_bootstrap_traintestqlear.pkl")
            ]
        }

        for title_suffix, config in scenarios_configs.items():
            scenario_data = []
            for name, filepath in config:
                try:
                    data = readpickle(filepath)
                    scenario_data.append((name, data["runs"][0], data["ground_truth"][0]))
                except FileNotFoundError:
                    print(f"Warning: {filepath} not found. Skipping {name}.")
            
            if scenario_data:
                full_title = f"{model_key} {title_suffix}"
                plot_combined_scenario_graphs(scenario_data, title=full_title)
                plot_precision_recall_curve_scenario(scenario_data, title=f"{full_title} PR Curve")
                
                for (name, y_prob, y_true) in scenario_data:
                    metrics, _ = compute_uq_metrics(y_true, y_prob)
                    all_metrics_data[name] = {k: float(f"{v:.4f}") for k, v in metrics.items()}

        # Save all aggregated metrics to a single CSV
        df = pd.DataFrame.from_dict(all_metrics_data, orient="index")
        df.to_csv(f"result/cancer_registry_{model_key}_metrics.csv")