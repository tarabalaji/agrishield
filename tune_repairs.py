import json

import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold

from seasonal_models import MODULES, SeasonalAgriShield

optuna.logging.set_verbosity(optuna.logging.WARNING)

data = pd.read_csv("data/shifted_seasonal_features.csv")

repair_data = data[data["Year"].between(2019, 2020)].copy()

base_model = SeasonalAgriShield()
base_model.load()

predictions = base_model.predict(repair_data)

groups = repair_data["Year"]
cv = GroupKFold(n_splits=2)

N_TRIALS = 100

best_parameters = {}
records = []

for name, config in MODULES.items():
    best_parameters[name] = {}

    X = predictions[config["features"]]

    for target in config["targets"]:
        print(f"\nOPTIMIZING REPAIR: {name} | {target}")

        actual = repair_data[target].to_numpy()
        original = predictions[target].to_numpy()

        residual = actual - original

        def objective(trial):

            params = {
                "n_estimators": trial.suggest_int("n_estimators", 10, 200, step=10),
                "learning_rate": trial.suggest_float(
                    "learning_rate", 0.005, 0.2, log=True
                ),
                "max_depth": trial.suggest_int("max_depth", 1, 4),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 3, 25),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "max_features": trial.suggest_categorical(
                    "max_features", [None, "sqrt", 0.6, 0.8]
                ),
            }

            errors = []

            for train_idx, val_idx in cv.split(X, residual, groups):
                model = GradientBoostingRegressor(**params, random_state=42)

                model.fit(X.iloc[train_idx], residual[train_idx])

                corrected = original[val_idx] + model.predict(X.iloc[val_idx])

                corrected = base_model.constrain_predictions(target, corrected)

                errors.append(mean_absolute_error(actual[val_idx], corrected))

            return np.mean(errors)

        study = optuna.create_study(
            direction="minimize", sampler=optuna.samplers.TPESampler(seed=42)
        )

        study.enqueue_trial(
            {
                "n_estimators": 50,
                "learning_rate": 0.05,
                "max_depth": 2,
                "min_samples_leaf": 5,
                "subsample": 1.0,
                "max_features": None,
            }
        )

        study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

        best_parameters[name][target] = study.best_params

        print("Best parameters:", study.best_params)
        print("Best CV MAE:", study.best_value)

        records.append(
            {
                "Module": name,
                "Target": target,
                "Original_MAE": mean_absolute_error(actual, original),
                "Repaired_CV_MAE": study.best_value,
                **study.best_params,
            }
        )

results = pd.DataFrame(records)

print("\nREPAIR OPTIMIZATION COMPLETE\n")
print(results.to_string(index=False))

with open("results/best_repair_hyperparameters.json", "w") as f:
    json.dump(best_parameters, f, indent=4)

results.to_csv("results/repair_hyperparameter_tuning.csv", index=False)
