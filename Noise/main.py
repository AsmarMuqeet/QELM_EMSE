from sklearn.linear_model import LinearRegression,LogisticRegression
from sklearn.metrics import mean_squared_error, accuracy_score
from sklearn.tree import DecisionTreeClassifier
from quri_parts.circuit.noise import NoiseModel
from quri_parts.core.operator import pauli_label

import model as Reservoirs
import util as U
import numpy as np
from tqdm.auto import tqdm
from qreservoir.reservoirs import IsingMagTraverseReservoir,RotationReservoir
from qreservoir.encoders import HEEncoder
from qreservoir.models import QELModel
from qulacs import Observable
from quri_parts.qulacs.circuit import circuit_from_qulacs

Xtrain = np.load("datasets/cancer_registry/XTRAIN.npy",allow_pickle=True)
Xtest = np.load("datasets/cancer_registry/XTEST.npy",allow_pickle=True)
ytrain = np.load("datasets/cancer_registry/YTRAIN.npy",allow_pickle=True)
ytest = np.load("datasets/cancer_registry/YTEST.npy",allow_pickle=True)


qubits = Xtrain.shape[1]
reservoir = Reservoirs.HEERotationReservoir(qubits,1)
noise_model = U.get_noise_model()
#noise_model = NoiseModel()
observables = []
for i in range(qubits):
    observables.append(pauli_label(f"Z{i}"))
for i in range(qubits):
    observables.append(pauli_label(f"X{i}"))
for i in range(qubits):
    observables.append(pauli_label(f"Y{i}"))


data = []
for i in tqdm(range(Xtrain.shape[0])):
    result = U.execute_zne(Xtrain[i],reservoir,observables,noise_model)
    data.append(result)

X = np.array(data)
log = LogisticRegression()
log.fit(X,ytrain)

#noise_model = U.get_noise_model()
data = []
for i in tqdm(range(Xtest.shape[0])):
    result = U.execute_zne(Xtest[i],reservoir,observables,noise_model)
    data.append(result)

preds = log.predict(data)
print(accuracy_score(ytest,preds))
#print(mean_squared_error(ytest,preds))
