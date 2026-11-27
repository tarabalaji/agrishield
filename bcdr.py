import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from seasonal_models import MODULES, SeasonalAgriShield


class BCDR:
    def __init__(self, base_model, hyperparameters=None):
        self.base_model = base_model
        self.hyperparameters = hyperparameters
        self.repairs = {}

    def fit_repairs(self, data):
        self.repairs = {}

        predictions = self.base_model.predict(data)

        for name, config in MODULES.items():
            self.repairs[name] = {}
            X = predictions[config["features"]]

            for target in config["targets"]:
                residual = data[target] - predictions[target]

                parameters = {
                    "n_estimators": 50,
                    "learning_rate": 0.05,
                    "max_depth": 2,
                    "min_samples_leaf": 5,
                }

                if self.hyperparameters is not None:
                    parameters.update(self.hyperparameters[name][target])

                repair = GradientBoostingRegressor(**parameters, random_state=42)

                repair.fit(X, residual)

                self.repairs[name][target] = repair

                print(f"Trained repair: {name} | {target}")

    def predict(self, data, selected_modules=None):

        if selected_modules is None:
            selected_modules = []

        working = data.copy()

        for name, config in MODULES.items():
            X = working[config["features"]]

            for target in config["targets"]:
                prediction = self.base_model.models[name][target].predict(X)

                prediction = self.base_model.constrain_predictions(target, prediction)

                if name in selected_modules:
                    correction = self.repairs[name][target].predict(X)

                    prediction += correction

                working[target] = self.base_model.constrain_predictions(
                    target, prediction
                )

        return working


if __name__ == "__main__":
    data = pd.read_csv("data/shifted_seasonal_features.csv")

    # Repair training: 2019–2020
    repair_data = data[(data["Split"] == "adaptation") & (data["Year"] <= 2020)].copy()

    # Repair selection: 2021
    selection_data = data[
        (data["Split"] == "adaptation") & (data["Year"] == 2021)
    ].copy()

    base_model = SeasonalAgriShield()
    base_model.load()

    bcdr = BCDR(base_model)

    print("\nTRAINING MODULE REPAIRS\n")

    bcdr.fit_repairs(repair_data)

    original = base_model.predict(selection_data)

    unchanged = bcdr.predict(selection_data, selected_modules=[])

    repaired = bcdr.predict(selection_data, selected_modules=list(MODULES))

    print("\nREPAIR VALIDATION\n")

    for config in MODULES.values():
        for target in config["targets"]:
            assert np.allclose(original[target], unchanged[target])

            original_mae = np.mean(np.abs(selection_data[target] - original[target]))

            repaired_mae = np.mean(np.abs(selection_data[target] - repaired[target]))

            print(f"\n{target}")
            print("Original MAE:", original_mae)
            print("Repaired MAE:", repaired_mae)

    print("\nAll repair mechanisms operational.")
