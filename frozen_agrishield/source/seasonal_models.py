from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict

MODEL_DIR = Path("models/seasonal")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BASE_FEATURES = [
    "MeanMinTemp",
    "MeanMaxTemp",
    "TotalPrecipitation",
    "TotalReferenceET",
    "HotDays",
    "DryDays",
    "MaxTemperature",
    "TemperatureVariability",
    "RegionCode",
    "IrrigationTarget",
]

MODULES = {
    "soil_moisture": {"features": BASE_FEATURES, "targets": ["MeanSoilWater"]},
    "evapotranspiration": {
        "features": BASE_FEATURES + ["MeanSoilWater"],
        "targets": ["TotalActualET"],
    },
    "water_stress": {
        "features": BASE_FEATURES + ["MeanSoilWater", "TotalActualET"],
        "targets": ["MeanWaterStress"],
    },
    "agricultural_response": {
        "features": BASE_FEATURES
        + ["MeanSoilWater", "TotalActualET", "MeanWaterStress"],
        "targets": ["Dry yield (tonne/ha)", "Seasonal irrigation (mm)"],
    },
}


class SeasonalAgriShield:
    def __init__(self, hyperparameters=None):

        self.models = {}

        default_parameters = {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 3,
            "min_samples_leaf": 5,
        }

        for name, config in MODULES.items():
            self.models[name] = {}

            for target in config["targets"]:
                parameters = default_parameters.copy()

                if hyperparameters is not None:
                    parameters.update(hyperparameters[name][target])

                self.models[name][target] = GradientBoostingRegressor(
                    **parameters, random_state=42
                )

    def constrain_predictions(self, target, values):

        if target == "MeanWaterStress":
            return np.clip(values, 0, 1)

        return np.maximum(values, 0)

    def train(self, data):

        working = data.copy()

        groups = data["Year"]
        cv = GroupKFold(n_splits=5)

        for name, config in MODULES.items():
            X = working[config["features"]]

            for target in config["targets"]:
                y = data[target]

                model = self.models[name][target]

                # Generate out-of-fold upstream predictions
                oof = cross_val_predict(model, X, y, groups=groups, cv=cv)

                model.fit(X, y)

                working[target] = self.constrain_predictions(target, oof)

                print(f"Trained {name}: {target} ({len(y)} samples)")

    def predict(self, data):

        working = data.copy()

        for name, config in MODULES.items():
            X = working[config["features"]]

            for target in config["targets"]:
                values = self.models[name][target].predict(X)

                working[target] = self.constrain_predictions(target, values)

        return working

    def evaluate(self, data):

        predictions = self.predict(data)

        results = []

        for name, config in MODULES.items():
            for target in config["targets"]:
                results.append(
                    {
                        "Module": name,
                        "Target": target,
                        "MAE": mean_absolute_error(data[target], predictions[target]),
                        "R2": r2_score(data[target], predictions[target]),
                    }
                )

        return pd.DataFrame(results)

    def save(self):

        for name, models in self.models.items():
            joblib.dump(models, MODEL_DIR / f"{name}.joblib")

    def load(self):

        for name in MODULES:
            self.models[name] = joblib.load(MODEL_DIR / f"{name}.joblib")


if __name__ == "__main__":
    data = pd.read_csv("data/seasonal_features.csv")

    train = data[data["Split"] == "train"]
    validation = data[data["Split"] == "validation"]

    model = SeasonalAgriShield()

    print("\nTRAINING SEASONAL MODULES\n")

    model.train(train)

    print("\nVALIDATION RESULTS\n")

    print(model.evaluate(validation).to_string(index=False))

    model.save()

    print("\nAll seasonal modules saved successfully.")
