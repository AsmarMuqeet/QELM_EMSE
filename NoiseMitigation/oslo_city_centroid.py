import os
# Prevent thread thrashing if your quantum simulator (like Qulacs) uses OpenMP
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import pickle
from joblib import Parallel, delayed
from quri_parts.circuit.noise import NoiseModel
from quri_parts.core.operator import pauli_label
import model as Reservoirs
import util as U

if __name__ == "__main__":

    # Load data
    X_full = np.load("datasetsfull/oslo_city/XTEST.npy", allow_pickle=True)
    y_full = np.load("datasetsfull/oslo_city/YTEST.npy", allow_pickle=True)
    
    print(f"Full X shape: {X_full.shape}")
    print(f"Full y shape: {y_full.shape}")
    
    qubits = X_full.shape[1]
    unique_classes = np.unique(y_full)
    N_JOBS = -1
    
    # Generate observables
    observables = [pauli_label(f"Z{i}") for i in range(qubits)] + \
                  [pauli_label(f"X{i}") for i in range(qubits)] + \
                  [pauli_label(f"Y{i}") for i in range(qubits)]
    
    with open("best_oslo_city_reservoir.pkl", "rb") as outfile:
        reservoir_dict = pickle.load(outfile)
    
    noise_configs = [
        (U.get_noise_model_sherbrooke(), "sherbrooke"),
        (U.get_noise_model_torino(), "torino"),
        (U.get_noise_model_fez(), "fez")
    ]
    
    # We will store all results in a single list to build a comprehensive DataFrame
    all_results = []
    
    with Parallel(n_jobs=N_JOBS) as parallel:
        
        # ---------------------------
        # 1. Ideal Centroids & Variance
        # ---------------------------
        print("Computing Ideal Stats...")
        for k, model in tqdm(reservoir_dict.items(), desc="Ideal Reservoirs"):
            data = parallel(delayed(U.execute_process)(x, model, observables, None) for x in X_full)
            data = np.array(data)
            
            for cls in unique_classes:
                class_data = data[y_full == cls]
                means = class_data.mean(axis=0)
                variances = class_data.var(axis=0)  # Within-class variance
                
                for f_idx, (m, v) in enumerate(zip(means, variances)):
                    all_results.append({
                        "Method": "Ideal",
                        "Reservoir": k,
                        "Noise_Model": "None",
                        "Class_Label": cls,
                        "Feature_Index": f_idx,
                        "Mean": m,
                        "Variance": v
                    })
            
        # ---------------------------
        # 2. ZNE Centroids & Variance
        # ---------------------------
        print("\nComputing ZNE Stats...")
        for k, model in tqdm(reservoir_dict.items(), desc="ZNE Reservoirs"):
            for _, name in tqdm(noise_configs, desc=f"Noise Models for {k}", leave=False):
                data = parallel(delayed(U.execute_zne_poly)(x, model, observables, name) for x in X_full)
                data = np.array(data)
                
                for cls in unique_classes:
                    class_data = data[y_full == cls]
                    means = class_data.mean(axis=0)
                    variances = class_data.var(axis=0)
                    
                    for f_idx, (m, v) in enumerate(zip(means, variances)):
                        all_results.append({
                            "Method": "ZNE",
                            "Reservoir": k,
                            "Noise_Model": name,
                            "Class_Label": cls,
                            "Feature_Index": f_idx,
                            "Mean": m,
                            "Variance": v
                        })

        # ---------------------------
        # 3. Qlear Centroids & Variance
        # ---------------------------
        print("\nComputing Qlear Stats...")
        for k, model in tqdm(reservoir_dict.items(), desc="Qlear Reservoirs"):
            for _, name in tqdm(noise_configs, desc=f"Noise Models for {k}", leave=False):
                data = parallel(delayed(U.execute_qlear)(x, model, observables, name) for x in X_full)
                data = np.array(data)
                
                for cls in unique_classes:
                    class_data = data[y_full == cls]
                    means = class_data.mean(axis=0)
                    variances = class_data.var(axis=0)
                    
                    for f_idx, (m, v) in enumerate(zip(means, variances)):
                        all_results.append({
                            "Method": "Qlear",
                            "Reservoir": k,
                            "Noise_Model": name,
                            "Class_Label": cls,
                            "Feature_Index": f_idx,
                            "Mean": m,
                            "Variance": v
                        })

    # ---------------------------
    # DataFrame Generation
    # ---------------------------
    print("\nProcessing and saving results...")
    
    # 1. Detailed Combined DataFrame
    df_detailed = pd.DataFrame(all_results)
    df_detailed.to_csv("result/oslo_city_all_features_detailed.csv", index=False)
    
    # 2. Paper-Ready Summary DataFrame
    # Group by everything except the Feature_Index to get aggregated statistics
    # Total within-class variance is typically the sum of feature variances (trace of the covariance matrix)
    df_summary = df_detailed.groupby(['Method', 'Reservoir', 'Noise_Model', 'Class_Label']).agg(
        Total_Within_Class_Variance=('Variance', 'sum'),
        Avg_Feature_Mean=('Mean', 'mean'),
        Max_Feature_Variance=('Variance', 'max')
    ).reset_index()
    
    # Sort for cleaner reading in the paper
    df_summary = df_summary.sort_values(by=['Method', 'Noise_Model', 'Class_Label'])
    df_summary.to_csv("result/oslo_city_paper_summary_statistics.csv", index=False)
    
    df_global_variance = df_summary.groupby(['Method', 'Reservoir', 'Noise_Model']).agg(
        Global_V_within=('Total_Within_Class_Variance', 'mean') 
    ).reset_index()
    df_global_variance.to_csv("result/oslo_city_global_v_within.csv", index=False)
    
    print("Done! Saved 'oslo_city_all_features_detailed.csv' and 'oslo_city_paper_summary_statistics.csv'.")