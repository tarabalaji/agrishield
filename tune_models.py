import json

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_predict

from seasonal_models import MODULES

data = pd.read_csv("data/seasonal_features.csv")

train = data[data["Split"] == "train"].copy()

working = train.copy()
groups = train["Year"]

cv = GroupKFold(n_splits=5)

PARAMETERS = {
    "n_estimators": [50, 100, 200, 300, 500],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "max_depth": [2, 3, 4, 5],
    "min_samples_leaf": [3, 5, 10, 15],
    "subsample": [0.7, 0.85, 1.0],
    "max_features": [None, "sqrt", 0.8],
}

best_parameters = {}
records = []

for name, config in MODULES.items():
    best_parameters[name] = {}

    X = working[config["features"]]

    for target in config["targets"]:
        print(f"\nTUNING: {name} | {target}")

        y = train[target]

        search = RandomizedSearchCV(
            estimator=GradientBoostingRegressor(random_state=42),
            param_distributions=PARAMETERS,
            n_iter=40,
            scoring="neg_mean_absolute_error",
            cv=cv,
            n_jobs=-1,
            random_state=42,
            verbose=1,
            refit=True,
        )

        search.fit(X, y, groups=groups)

        best_model = search.best_estimator_

        best_parameters[name][target] = search.best_params_

        print("Best parameters:", search.best_params_)
        print("Best CV MAE:", -search.best_score_)

        oof = cross_val_predict(best_model, X, y, groups=groups, cv=cv, n_jobs=-1)

        if target == "MeanWaterStress":
            oof = np.clip(oof, 0, 1)
        else:
            oof = np.maximum(oof, 0)

        working[target] = oof

        records.append(
            {
                "Module": name,
                "Target": target,
                "CV_MAE": -search.best_score_,
                **search.best_params_,
            }
        )

results = pd.DataFrame(records)

print("\nHYPERPARAMETER TUNING COMPLETE\n")
print(results.to_string(index=False))

with open("results/best_hyperparameters.json", "w") as f:
    json.dump(best_parameters, f, indent=4)

results.to_csv("results/hyperparameter_tuning.csv", index=False)
