import os
# Prevent thread thrashing if your quantum simulator (like Qulacs) uses OpenMP
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.utils import resample
from joblib import Parallel, delayed
import uncertainty_toolbox as uct

from quri_parts.circuit.noise import NoiseModel
from quri_parts.core.operator import pauli_label

import model as Reservoirs
import util as U


def extract_features(X, model, observables, noise_model=None, method="process", n_jobs=-1):
    """
    Step 1: Extract quantum features in parallel.
    """
    def _exec(x):
        if method == "sampling":
            return U.execute_sampling(x, model, observables, noise_model)
        elif method == "zne_poly":
            return U.execute_zne_poly(x, model, observables, noise_model)
        elif method == "qlear":
            return U.execute_qlear(x, model, observables, noise_model)
        else:
            return U.execute_process(x, model, observables, noise_model)

    data = Parallel(n_jobs=n_jobs, backend="loky")(delayed(_exec)(x) for x in X)
    return np.array(data)

def fast_bootstrap_inference(F_train, y_train, F_test, n_bootstrap, n_jobs=-1):
    """
    Step 2: Bootstrap purely classically using the pre-computed quantum features.
    """
    def _single_boot():
        F_bs, y_bs = resample(F_train, y_train)
        log = LinearRegression().fit(F_bs, y_bs)
        return log.predict(F_test)

    y_preds = Parallel(n_jobs=n_jobs)(delayed(_single_boot)() for _ in range(n_bootstrap))
    return np.array(y_preds)

def run_uncertainty_experiment(exp_name, train_method="process", test_method="process", noise_scenario="ideal", n_bootstrap=100):
    
    X_train = np.load("datasetsfull/orona_data/XTRAIN.npy", allow_pickle=True)
    X_test = np.load("datasetsfull/orona_data/XTEST.npy", allow_pickle=True)
    y_train = np.load("datasetsfull/orona_data/YTRAIN.npy", allow_pickle=True)
    y_test = np.load("datasetsfull/orona_data/YTEST.npy", allow_pickle=True)

    qubits = X_train.shape[1]
    observables = [pauli_label(f"{op}{i}") for op in ["Z", "X", "Y"] for i in range(qubits)]

    with open("best_orona_reservoir.pkl", "rb") as outfile:
        reservoir_dict = pickle.load(outfile)

    noise_names = ["sherbrooke", "torino", "fez"] if noise_scenario != "ideal" else [None]

    for name in (tqdm(noise_names, desc=f"Running {exp_name}") if noise_names[0] else noise_names):
        train_noise = name if noise_scenario == "traintestnoise" else None
        test_noise = name if noise_scenario in ["testnoise", "traintestnoise"] else None

        for model_key, model in reservoir_dict.items():
            
            # 1. ONE-TIME Parallel Quantum Feature Extraction
            F_train = extract_features(X_train, model, observables, train_noise, method=train_method)
            F_test  = extract_features(X_test, model, observables, test_noise, method=test_method)

            # 2. Parallel Classical Bootstrapping
            y_preds = fast_bootstrap_inference(F_train, y_train, F_test, n_bootstrap)

            # 3. Calculate Results
            pred_mean = np.mean(y_preds, axis=0)
            pred_std = np.std(y_preds, axis=0)

            result = pd.DataFrame({
                "mean": pred_mean,
                "std": pred_std,
                "ground_truth": y_test
            })


            if exp_name == "ideal":
                filename = f"result/orona_{model_key}_ideal_bootstrap.csv"
            elif exp_name == "testnoise":
                filename = f"result/orona_{model_key}_{name}_bootstrap.csv"
            elif exp_name == "traintestnoise":
                filename = f"result/orona_{model_key}_{name}_bootstrap_traintest.csv"
            elif exp_name == "testzne":
                filename = f"result/orona_{model_key}_{name}_bootstrap_testzne.csv"
            elif exp_name == "traintestzne":
                filename = f"result/orona_{model_key}_{name}_bootstrap_traintestzne.csv"
            elif exp_name == "testqlear":
                filename = f"result/orona_{model_key}_{name}_bootstrap_testqlear.csv"
            elif exp_name == "traintestqlear":
                filename = f"result/orona_{model_key}_{name}_bootstrap_traintestqlear.csv"
                
            result.to_csv(filename, index=False)



def get_mean_adversarial_group_calibration(adv_group_metric_dic, print_group_num=3, result_dict=None):
    if result_dict is None: 
        result_dict = {}
        
    for a_group_cali_type, a_group_cali_dic in adv_group_metric_dic.items():
        if a_group_cali_type == 'ma_adv_group_cal':
            num_groups = a_group_cali_dic["group_sizes"].shape[0]
            print_idxs = [int(x) for x in np.linspace(1, num_groups - 1, print_group_num)]
            for idx in print_idxs:
                key = f'AGC_GS_{a_group_cali_dic["group_sizes"][idx]:.2f}'
                result_dict[key] = a_group_cali_dic["adv_group_cali_mean"][idx]
                
    return result_dict


def generate_scenario_list(model_prefix="orona"):
    """
    Dynamically generates the list of scenarios and their expected file paths.
    """
    scenarios = [{"name": f"{model_prefix}_Ideal", "file": f"result/{model_prefix}_ideal_bootstrap.csv"}]
    
    noise_models = ["sherbrooke", "torino", "fez"]
    
    exp_mappings = {
        "TN": "",                     # TestNoise
        "TTN": "_traintest",          # TrainTestNoise
        "TZ": "_testzne",             # TestZne
        "TTZ": "_traintestzne",       # TrainTestZne
        "TQ": "_testqlear",           # TestQlear
        "TTQ": "_traintestqlear"      # TrainTestQlear
    }
    
    for prefix, suffix in exp_mappings.items():
        for noise in noise_models:
            name = f"{model_prefix}_{prefix}_{noise.capitalize()}"
            filename = f"result/{model_prefix}_{noise}_bootstrap{suffix}.csv"
            scenarios.append({"name": name, "file": filename})
            
    return scenarios

def plot_single_scenario(name, mean, std, y, save_prefix, n_subset=50):
    """
    Generates standalone plots for the Ideal scenario matching the custom style 
    used in the combined plots (no uncertainty_toolbox visualization).
    """
    # 1. Single Calibration Plot
    plt.figure(figsize=(8, 6))
    plt.plot([0, 1], [0, 1], "--", color="black", label="Perfect Calibration", linewidth=2)
    
    exp_props, obs_props = uct.metrics_calibration.get_proportion_lists_vectorized(mean, std, y)
    plt.plot(exp_props, obs_props, label=name, color="blue", alpha=0.8, linewidth=1.5)

    plt.xlabel("Expected Proportion")
    plt.ylabel("Observed Proportion")
    plt.title(f"Calibration Curve: {name}")
    plt.legend(loc='upper left', fontsize='small')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_calibration.svg", format="svg", bbox_inches="tight")
    plt.close()

    # 2. Single Ordered Intervals Plot
    plt.figure(figsize=(10, 5))
    order = np.argsort(y)
    y_sorted = y[order]
    mean_sorted = mean[order]
    std_sorted = std[order]
    
    total_points = len(y)
    subset_idx = np.linspace(0, total_points - 1, min(n_subset, total_points)).astype(int)
    x_vals = np.arange(len(subset_idx))
    
    plt.fill_between(x_vals, 
                     mean_sorted[subset_idx] - 1.96 * std_sorted[subset_idx], 
                     mean_sorted[subset_idx] + 1.96 * std_sorted[subset_idx], 
                     color='blue', alpha=0.2, label="95% Interval")
    plt.plot(x_vals, mean_sorted[subset_idx], 'b-', alpha=0.8, label="Mean Prediction")
    plt.plot(x_vals, y_sorted[subset_idx], 'kx', markersize=4, label="Ground Truth")
    
    plt.title(f"Ordered Prediction Intervals: {name}")
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_ordered_intervals.svg", format="svg", bbox_inches="tight")
    plt.close()

def plot_combined_calibration(scenario_data, save_path):
    """
    Generates a single calibration plot overlaying all noisy scenarios.
    """
    plt.figure(figsize=(12, 8))
    
    plt.plot([0, 1], [0, 1], "--", color="black", label="Perfect Calibration", linewidth=2)
    
    colors = plt.cm.tab20(np.linspace(0, 1, len(scenario_data)))
    
    for (name, data), color in zip(scenario_data.items(), colors):
        mean, std, y = data["mean"], data["std"], data["y"]
        exp_props, obs_props = uct.metrics_calibration.get_proportion_lists_vectorized(mean, std, y)
        plt.plot(exp_props, obs_props, label=name, color=color, alpha=0.8, linewidth=1.5)

    plt.xlabel("Expected Proportion")
    plt.ylabel("Observed Proportion")
    plt.title("Combined Scenario Calibration Plot (Noisy Scenarios)")
    
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0., fontsize='small', ncol=2)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, format="svg", bbox_inches="tight")
    plt.close()

def plot_small_multiples(scenario_data, save_path, n_subset=50):
    """
    Generates a grid of small subplots sharing identical axes to diagnose specific failures.
    Optimized for exactly 18 plots (6 columns x 3 rows).
    """
    n_scenarios = len(scenario_data)
    cols = 3  
    rows = int(np.ceil(n_scenarios / cols))
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.5), sharex=False, sharey=False)
    axes = axes.flatten()
    
    for i, (name, data) in enumerate(scenario_data.items()):
        ax = axes[i]
        mean, std, y = data["mean"], data["std"], data["y"]
        
        order = np.argsort(y)
        y_sorted = y[order]
        mean_sorted = mean[order]
        std_sorted = std[order]
        
        total_points = len(y)
        subset_idx = np.linspace(0, total_points - 1, min(n_subset, total_points)).astype(int)
        x_vals = np.arange(len(subset_idx))
        
        ax.fill_between(x_vals, 
                        mean_sorted[subset_idx] - 1.96 * std_sorted[subset_idx], 
                        mean_sorted[subset_idx] + 1.96 * std_sorted[subset_idx], 
                        color='blue', alpha=0.2, label="95% Interval")
        ax.plot(x_vals, mean_sorted[subset_idx], 'b-', alpha=0.8, label="Mean Prediction")
        ax.plot(x_vals, y_sorted[subset_idx], 'kx', markersize=4, label="Ground Truth")
        
        ax.set_title(name.replace("orona_", ""), fontsize=10.5, fontweight="bold")
        ax.tick_params(axis='both', which='major', labelsize=10)
        
        if i == 0:
            ax.legend(loc="upper left", fontsize=7)
            
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
        
    plt.tight_layout()
    plt.savefig(save_path, format="svg", bbox_inches="tight")
    plt.close()

if __name__ == '__main__':
    n_boot = 100

    # Run all optimized experiments
    run_uncertainty_experiment("ideal",          "process",  "process",  "ideal",          n_boot)
    run_uncertainty_experiment("testnoise",        "process",  "process",  "testnoise",      n_boot)
    run_uncertainty_experiment("traintestnoise",   "process",  "process",  "traintestnoise", n_boot)
    run_uncertainty_experiment("testzne",        "process",  "zne_poly", "testnoise",      n_boot)
    run_uncertainty_experiment("traintestzne",   "zne_poly", "zne_poly", "traintestnoise", n_boot)
    run_uncertainty_experiment("testqlear",      "process",  "qlear",    "testnoise",      n_boot)
    run_uncertainty_experiment("traintestqlear", "qlear",    "qlear",    "traintestnoise", n_boot)

    # 1. Generate the list of files to process
    with open("best_orona_reservoir.pkl", "rb") as outfile:
        reservoir_dict = pickle.load(outfile)

    for model_key, model in reservoir_dict.items():
        scenarios = generate_scenario_list(model_prefix=f"orona_{model_key}")
        scenario_plot_data = {}
        results = []

        # 2. Process each scenario sequentially
        for scenario in tqdm(scenarios, desc="Processing Scenarios"):
            filepath = scenario["file"]
            name = scenario["name"]
            
            if not os.path.exists(filepath):
                print(f"Skipping {name}: File not found")
                continue
                
            # Read data
            df = pd.read_csv(filepath)
            mean, std, y = df["mean"].values, df["std"].values, df["ground_truth"].values

            # Calculate metrics
            all_metrics = uct.get_all_metrics(mean, std, y)
            metrics_row = {"name": name}
            
            # Flatten metrics dictionary
            for k, v in all_metrics.get('avg_calibration', {}).items():
                metrics_row[f'avg_calibration_{k}'] = v

            for scores in ['sharpness', 'scoring_rule']:
                for k, v in all_metrics.get(scores, {}).items():
                    metrics_row[f'{scores}_{k}'] = v
                    
            if 'adv_group_calibration' in all_metrics:
                metrics_row = get_mean_adversarial_group_calibration(
                    all_metrics['adv_group_calibration'], 
                    result_dict=metrics_row
                )
                
            results.append(metrics_row)
            
            # Route Ideal to individual custom plots, everything else to the combined dictionary
            if "Ideal" in name:
                plot_single_scenario(name, mean, std, y, save_prefix=f"result/{name}")
            else:
                scenario_plot_data[name] = {"mean": mean, "std": std, "y": y}

        if results:
            df_metrics = pd.DataFrame(results)
            df_metrics.to_csv(f"result/orona_{model_key}_metrics_bootstrap.csv", index=False)

        # 3. Generate the grouped visualizations
        if scenario_plot_data:
            calibration_path = f"result/orona_{model_key}_combined_calibration.svg"
            plot_combined_calibration(scenario_plot_data, calibration_path)
            
            small_multiples_path = f"result/orona_{model_key}_small_multiples.svg"
            plot_small_multiples(scenario_plot_data, small_multiples_path, n_subset=50)

            print(f"Processing complete for {model_key}. Custom style plots saved.")
        else:
            print("No data processed. Check if the CSV files exist.")