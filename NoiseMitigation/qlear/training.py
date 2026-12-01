import pickle

from mambular.models import MambularRegressor
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd

data = pd.read_csv("train.csv")
X = data.drop(columns=["target"])
#X = X.drop(columns=["width","depth","1q","2q"])
y = np.array(data["target"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

regressor = MambularRegressor(treat_all_integers_as_numerical=True)
regressor.fit(X_train, y_train, max_epochs=1000, checkpoint_path = "qlear_checkpoints")
print(regressor.evaluate(X_test, y_test))
with open("qlear_model", "wb") as f:
    pickle.dump(regressor,f)
print("model saved")