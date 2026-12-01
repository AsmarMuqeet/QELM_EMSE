from quri_parts.circuit.noise import NoiseModel
from quri_parts.core.operator import pauli_label

import model as Reservoirs
import pickle
import numpy as np
import util as U
from tqdm.auto import tqdm

circuits = []
noise_model = NoiseModel()
noise_model2 = U.get_noise_model_sherbrooke()


Xtrain = np.load("datasets/cancer_registry/XTRAIN.npy",allow_pickle=True)
Xtest = np.load("datasets/cancer_registry/XTEST.npy",allow_pickle=True)
qubits = Xtrain.shape[1]
observables = []
for i in range(qubits):
    observables.append(pauli_label(f"Z{i}"))
for i in range(qubits):
    observables.append(pauli_label(f"X{i}"))
for i in range(qubits):
    observables.append(pauli_label(f"Y{i}"))
reservoir_list = [Reservoirs.HEEIsingReservoir, Reservoirs.HEERotationReservoir]
for reservoir in tqdm(reservoir_list):
    model = reservoir(qubits,1)
    for x in Xtrain:
        circ = model.compile(x)
        for observable in observables:
            result = U.execute_circuit(circ,observable,noise_model)
            result2 = U.execute_circuit(circ, observable, noise_model2)
            circuits.append((circ,result2[0],result[0]))

    for x in Xtest:
        circ = model.compile(x)
        for observable in observables:
            result = U.execute_circuit(circ,observable,noise_model)
            result2 = U.execute_circuit(circ, observable, noise_model2)
            circuits.append((circ,result2[0],result[0]))

Xtrain = np.load("datasetsfull/orona_data/XTRAIN.npy",allow_pickle=True)
Xtest = np.load("datasetsfull/orona_data/XTEST.npy",allow_pickle=True)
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
for reservoir in tqdm(reservoir_list):
    model = reservoir(qubits,1)
    for x in Xtrain:
        circ = model.compile(x)
        for observable in observables:
            result = U.execute_circuit(circ,observable,noise_model)
            result2 = U.execute_circuit(circ, observable, noise_model2)
            circuits.append((circ,result2[0],result[0]))

    for x in Xtest:
        circ = model.compile(x)
        for observable in observables:
            result = U.execute_circuit(circ,observable,noise_model)
            result2 = U.execute_circuit(circ, observable, noise_model2)
            circuits.append((circ,result2[0],result[0]))

Xtrain = np.load("datasetsfull/oslo_city/XTRAIN.npy",allow_pickle=True)
Xtest = np.load("datasetsfull/oslo_city/XTEST.npy",allow_pickle=True)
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
for reservoir in tqdm(reservoir_list):
    model = reservoir(qubits,1)
    for x in Xtrain:
        circ = model.compile(x)
        for observable in observables:
            result = U.execute_circuit(circ,observable,noise_model)
            result2 = U.execute_circuit(circ, observable, noise_model2)
            circuits.append((circ,result2[0],result[0]))

    for x in Xtest:
        circ = model.compile(x)
        for observable in observables:
            result = U.execute_circuit(circ,observable,noise_model)
            result2 = U.execute_circuit(circ, observable, noise_model2)
            circuits.append((circ,result2[0],result[0]))

with open("training_data.pkl", "wb") as outfile:
    pickle.dump(circuits, outfile)