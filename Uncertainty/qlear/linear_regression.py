import pickle

from mambular.models import MambularRegressor
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb

data = pd.read_csv("train.csv")
X = data.drop(columns=["target"])
#X = X.drop(columns=["width","depth","1q","2q"])
y = np.array(data["target"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
hyper_params = {
        'task': 'train',
        'boosting_type': 'gbdt',
        'objective': 'regression',
        'metric': ['l1', 'l2'],
        'n_estimators': 10000,
        'learning_rate': 0.09,
        'num_leaves': 240,
        'max_depth': 12,
        'min_data_in_leaf': 400,
        'bagging_fraction': 0.9,
        'bagging_freq': 1,
        'feature_fraction': 0.3,
        "num_iterations": 100000,
        'verbose':-1
    }
regressor = lgb.LGBMRegressor(**hyper_params)
#regressor = xgb.XGBRegressor(n_estimators=1000, max_depth=12, eta=0.1, subsample=0.7, colsample_bytree=0.8)
regressor.fit(X_train, y_train)
preds = regressor.predict(X_test)
print(mean_squared_error(y_test,preds))
with open("qlear_model_lgb", "wb") as f:
    pickle.dump(regressor,f)
print("model saved")