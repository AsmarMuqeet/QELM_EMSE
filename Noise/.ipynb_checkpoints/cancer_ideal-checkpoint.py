from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from quri_parts.circuit.noise import NoiseModel
from quri_parts.core.operator import pauli_label
import model as Reservoirs
import util as U
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import pickle

Xtrain = np.load("datasetsfull/cancer_registry/XTRAIN.npy",allow_pickle=True)
Xtest = np.load("datasetsfull/cancer_registry/XTEST.npy",allow_pickle=True)
ytrain = np.load("datasetsfull/cancer_registry/YTRAIN.npy",allow_pickle=True)
ytest = np.load("datasetsfull/cancer_registry/YTEST.npy",allow_pickle=True)
qubits = Xtrain.shape[1]
print(qubits)

noise_model = NoiseModel()
observables = []
for i in range(qubits):
    observables.append(pauli_label(f"Z{i}"))
for i in range(qubits):
    observables.append(pauli_label(f"X{i}"))
for i in range(qubits):
    observables.append(pauli_label(f"Y{i}"))

reservoir_list = [Reservoirs.HEEIsingReservoir, Reservoirs.HEERotationReservoir]
best = {}
df = pd.DataFrame(columns=['reservoir', 'iteration','accuracy'])
for reservoir in tqdm(reservoir_list):
    accuracy_min=-1
    for i in tqdm(range(10),leave=False):
        data = []
        model = reservoir(qubits,1)
        for x in Xtrain:
            result = U.execute_process(x,model,observables,noise_model)
            data.append(result)
        data = np.array(data)

        log = LogisticRegression()
        log.fit(data,ytrain)
        data = []
        for x in Xtest:
            result = U.execute_process(x,model,observables,noise_model)
            data.append(result)
        data = np.array(data)
        preds = log.predict(data)
        error = accuracy_score(ytest,preds)
        if error>accuracy_min:
            accuracy_min = error
            best[reservoir.__name__] = model

        df.loc[len(df)] = {"reservoir":reservoir.__name__,"iteration":i+1,"accuracy":error}
        df.to_csv("result/cancer_ideal.csv",index=False)
with open('best_cancer_reservoir.pkl', 'wb') as outfile:
    pickle.dump(best,outfile)