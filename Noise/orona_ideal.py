from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from quri_parts.circuit.noise import NoiseModel
from quri_parts.core.operator import pauli_label
import model as Reservoirs
import util as U
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import pickle

Xtrain = np.load("datasetsfull/orona_data/XTRAIN.npy",allow_pickle=True)
Xtest = np.load("datasetsfull/orona_data/XTEST.npy",allow_pickle=True)
ytrain = np.load("datasetsfull/orona_data/YTRAIN.npy",allow_pickle=True)
ytest = np.load("datasetsfull/orona_data/YTEST.npy",allow_pickle=True)
qubits = Xtrain.shape[1]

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
df = pd.DataFrame(columns=['reservoir', 'iteration','error'])
for reservoir in tqdm(reservoir_list):
    error_min=9999
    for i in tqdm(range(10),leave=False):
        data = []
        model = reservoir(3,1)
        for x in Xtrain:
            result = U.execute_process(x,model,observables,noise_model)
            data.append(result)
        data = np.array(data)

        log = LinearRegression()
        log.fit(data,ytrain)
        data = []
        for x in Xtest:
            result = U.execute_process(x,model,observables,noise_model)
            data.append(result)
        data = np.array(data)
        preds = log.predict(data)
        error = mean_squared_error(ytest,preds)
        if error<error_min:
            error_min = error
            best[reservoir.__name__] = model

        df.loc[len(df)] = {"reservoir":reservoir.__name__,"iteration":i+1,"error":error}
        df.to_csv("result/orona_ideal.csv",index=False)
with open('best_orona_reservoir.pkl', 'wb') as outfile:
    pickle.dump(best,outfile)