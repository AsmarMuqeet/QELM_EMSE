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

Xtrain = np.load("datasets/cancer_registry/XTRAIN.npy",allow_pickle=True)
Xtest = np.load("datasets/cancer_registry/XTEST.npy",allow_pickle=True)
ytrain = np.load("datasets/cancer_registry/YTRAIN.npy",allow_pickle=True)
ytest = np.load("datasets/cancer_registry/YTEST.npy",allow_pickle=True)
qubits = Xtrain.shape[1]


observables = []
for i in range(qubits):
    observables.append(pauli_label(f"Z{i}"))
for i in range(qubits):
    observables.append(pauli_label(f"X{i}"))
for i in range(qubits):
    observables.append(pauli_label(f"Y{i}"))

with open("best_cancer_reservoir.pkl","rb") as outfile:
    reservoir_dict = pickle.load(outfile)

df = pd.DataFrame(columns=["reservoir",'noise_model','accuracy',"run"])
for noise_model,name in tqdm([(U.get_noise_model_sherbrooke(),"sherbrooke"),(U.get_noise_model_torino(),"torino"),(U.get_noise_model_fez(),"fez")]):
    for iteration in tqdm(range(10)):
        for k in reservoir_dict.keys():
            data = []
            model = reservoir_dict[k]
            for x in Xtrain:
                result = U.execute_sampling(x,model,observables,noise_model)
                data.append(result)
            data = np.array(data)
    
            log = LogisticRegression()
            log.fit(data,ytrain)
            data = []
            for x in Xtest:
                result = U.execute_sampling(x,model,observables,noise_model)
                data.append(result)
            data = np.array(data)
            preds = log.predict(data)
            error = accuracy_score(ytest,preds)
            df.loc[len(df)] = {"reservoir":k,"noise_model":name,"accuracy":error,"run":iteration}
            df.to_csv("result/cancer_train_test_noise.csv",index=False)