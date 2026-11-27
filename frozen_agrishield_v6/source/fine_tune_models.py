import json

import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, cross_val_predict

from seasonal_models import MODULES

optuna.logging.set_verbosity(optuna.logging.WARNING)

data = pd.read_csv("data/seasonal_features.csv")

train = data[data["Split"] == "train"].copy()

working = train.copy()
groups = train["Year"]

cv = GroupKFold(n_splits=5)

with open("results/best_hyperparameters.json") as f:
    previous_parameters = json.load(f)

best_parameters = {}
records = []

N_TRIALS = 150

for name, config in MODULES.items():
    best_parameters[name] = {}
    X = working[config["features"]]

    for target in config["targets"]:
        print(f"\nOPTIMIZING: {name} | {target}")

        y = train[target]

        def constrain(values):
            if target == "MeanWaterStress":
                return np.clip(values, 0, 1)

            return np.maximum(values, 0)

        def objective(trial):

            params = {
                "n_estimators": trial.suggest_int("n_estimators", 25, 800, step=25),
                "learning_rate": trial.suggest_float(
                    "learning_rate", 0.005, 0.2, log=True
                ),
                "max_depth": trial.suggest_int("max_depth", 1, 6),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 25),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "max_features": trial.suggest_categorical(
                    "max_features", [None, "sqrt", 0.6, 0.8]
                ),
            }

            model = GradientBoostingRegressor(**params, random_state=42)

            errors = []

            for train_idx, val_idx in cv.split(X, y, groups):
                model.fit(X.iloc[train_idx], y.iloc[train_idx])

                predictions = constrain(model.predict(X.iloc[val_idx]))

                errors.append(mean_absolute_error(y.iloc[val_idx], predictions))

            return np.mean(errors)

        study = optuna.create_study(
            direction="minimize", sampler=optuna.samplers.TPESampler(seed=42)
        )

        study.enqueue_trial(previous_parameters[name][target])

        study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

        best_parameters[name][target] = study.best_params

        print("Best parameters:", study.best_params)
        print("Best CV MAE:", study.best_value)

        best_model = GradientBoostingRegressor(**study.best_params, random_state=42)

        oof = cross_val_predict(best_model, X, y, groups=groups, cv=cv, n_jobs=-1)

        working[target] = constrain(oof)

        records.append(
            {
                "Module": name,
                "Target": target,
                "CV_MAE": study.best_value,
                **study.best_params,
            }
        )

        with open("results/fine_tuned_hyperparameters.json", "w") as f:
            json.dump(best_parameters, f, indent=4)

results = pd.DataFrame(records)

print("\nFINE-TUNING COMPLETE\n")
print(results.to_string(index=False))

results.to_csv("results/fine_tuning_results.csv", index=False)
