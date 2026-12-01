import pickle

import torch
from mambular.models import MambularRegressor
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd

data = pd.read_csv("train.csv")
X = data.drop(columns=["target"])
#X = X.drop(columns=["width","depth","1q","2q"])
y = np.array(data["target"])
# regressor = MambularRegressor()
# regressor.build_model(X,y)
# checkpoint = torch.load("qlear_checkpoints/best_model.ckpt")
# regressor.task_model.load_state_dict(checkpoint["state_dict"])
with open("qlear_model","rb") as openfile:
    regressor = pickle.load(openfile)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
preds = regressor.predict(X_test)
print(preds.reshape(-1).shape)