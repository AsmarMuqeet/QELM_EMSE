import os
# Prevent thread thrashing if your quantum simulator (like Qulacs) uses OpenMP
os.environ["OMP_NUM_THREADS"] = "1"

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,f1_score
from quri_parts.circuit.noise import NoiseModel
from quri_parts.core.operator import pauli_label
import model as Reservoirs
import util as U
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import pickle
from joblib import Parallel, delayed

# 1. Load Data
Xtrain = np.load("datasetsfull/cancer_registry/XTRAIN.npy",allow_pickle=True)
Xtest = np.load("datasetsfull/cancer_registry/XTEST.npy",allow_pickle=True)
ytrain = np.load("datasetsfull/cancer_registry/YTRAIN.npy",allow_pickle=True)
ytest = np.load("datasetsfull/cancer_registry/YTEST.npy",allow_pickle=True)
qubits = Xtrain.shape[1]

# 2. Setup Observables
observables = []
for i in range(qubits):
    observables.append(pauli_label(f"Z{i}"))
    observables.append(pauli_label(f"X{i}"))
    observables.append(pauli_label(f"Y{i}"))

with open("best_cancer_reservoir.pkl","rb") as outfile:
    reservoir_dict = pickle.load(outfile)

# Pre-fetch noise models
noise_configs = [
    (U.get_noise_model_sherbrooke(), "sherbrooke"),
    (U.get_noise_model_torino(), "torino"),
    (U.get_noise_model_fez(), "fez")
]

# Use all available CPU cores
N_JOBS = -1 
records = []

# --- SWAPPED LOOPS ---
# Outer loop: Reservoirs. Inner loop: Noise models.
for k, model in tqdm(reservoir_dict.items(), desc="Reservoirs"):
    
    # --- PARALLELIZE TRAINING ---
    ideal_noise = None
    
    # Distribute the Xtrain evaluations across all CPU cores
    data_train = Parallel(n_jobs=N_JOBS)(
        delayed(U.execute_process)(x, model, observables, ideal_noise) for x in Xtrain
    )
    
    log = LogisticRegression()
    log.fit(np.array(data_train), ytrain)

    for _, name in tqdm(noise_configs, desc=f"Noise Models for {k}", leave=False):
        
        for iteration in tqdm(range(10), desc="Iterations", leave=False):
            # --- PARALLELIZE TESTING ---
            # Distribute the Xtest sampling across all CPU cores
            data_test = Parallel(n_jobs=N_JOBS)(
                delayed(U.execute_zne_poly)(x, model, observables, name) for x in Xtest
            )
            
            preds = log.predict(np.array(data_test))
            error = accuracy_score(ytest, preds)
            f1_error = f1_score(ytest, preds)
            
            records.append({
                "reservoir": k, 
                "noise_model": name, 
                "error": error,
                "f1_error":f1_error, 
                "run": iteration
            })

# Save once at the end (much faster than saving inside the inner loop)
df = pd.DataFrame(records)
df.to_csv("result/cancer_test_noise_zne.csv",index=False)