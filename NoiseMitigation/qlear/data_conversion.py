import numpy as np
import pickle
import pandas as pd
from quri_parts.circuit.noise import NoiseModel
from quri_parts.circuit.transpile.clifford_approximation import CliffordApproximationTranspiler
from quri_parts.core.operator import pauli_label
import util as U
from tqdm.auto import tqdm

X = pd.DataFrame(columns=['width', 'depth','1q','2q','Z',"X","Y","O","target"])
with open('training_data.pkl', 'rb') as f:
    circuits = pickle.load(f)

for circuit,o,y in tqdm(circuits):
    features = U.get_static_features(circuit)
    features["O"] = o
    features["target"] = y
    features = U.add_dynamic_features(features, circuit)
    X.loc[len(X)] = features
    X.to_csv("train.csv",index=False)