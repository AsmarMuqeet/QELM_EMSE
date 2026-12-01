import os
# Prevent thread thrashing with Qulacs/simulators
os.environ["OMP_NUM_THREADS"] = "1"

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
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

observables = []
for i in range(qubits):
    observables.append(pauli_label(f"Z{i}"))
    observables.append(pauli_label(f"X{i}"))
    observables.append(pauli_label(f"Y{i}"))

with open("best_cancer_reservoir.pkl","rb") as outfile:
    reservoir_dict = pickle.load(outfile)

NOISE_MODELS = [
    (U.get_noise_model_sherbrooke(), "sherbrooke"),
    (U.get_noise_model_torino(), "torino"),
    (U.get_noise_model_fez(), "fez")
]

N_JOBS = -1
records = []

for k, model in tqdm(reservoir_dict.items(), desc="Reservoirs"):
    for iteration in tqdm(range(10), desc="Iterations", leave=False):
        
        # --- 1. DATA GENERATION (Parallelized & Decoupled) ---
        # Generate ALL sampling data for this iteration upfront.
        # This prevents re-sampling the same test data for different training models.
        iteration_data = {}
        for _, name in NOISE_MODELS:
            
            train_data = Parallel(n_jobs=N_JOBS)(
                delayed(U.execute_process)(x, model, observables, name) for x in Xtrain
            )
            test_data = Parallel(n_jobs=N_JOBS)(
                delayed(U.execute_process)(x, model, observables, name) for x in Xtest
            )
            
            iteration_data[name] = {
                "train": np.array(train_data),
                "test": np.array(test_data)
            }
        
        # --- 2. CROSS-TRAINING AND TESTING (In-Memory) ---
        # Now that all data is generated, we do the fast matrix operations
        for train_name in iteration_data.keys():
            log = LogisticRegression()
            log.fit(iteration_data[train_name]["train"], ytrain)
            
            for test_name in iteration_data.keys():
                if train_name == test_name:
                    continue
                    
                preds = log.predict(iteration_data[test_name]["test"])
                error = accuracy_score(ytest, preds)
                f1_error = f1_score(ytest, preds)
                
                records.append({
                    "reservoir": k,
                    "train_noise_model": train_name,
                    "test_noise_model": test_name,
                    "error": error,
                    "f1_error": f1_error,
                    "run": iteration
                })

# Save once at the end
df = pd.DataFrame(records)
# Ensure the directory exists before saving
os.makedirs("result", exist_ok=True)
df.to_csv("result/cancer_train_test_noise_cross.csv",index=False)