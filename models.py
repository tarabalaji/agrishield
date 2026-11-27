from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

BASE_FEATURES = [
    "MinTemp",
    "MaxTemp",
    "Precipitation",
    "ReferenceET",
    "IrrigationTarget",
    "RegionCode",
    "dap",
]

MODULES = {
    "soil_moisture": {
        "features": BASE_FEATURES + ["Wr_prev", "ActualET_prev", "z_root_prev"],
        "target": "Wr",
    },
    "evapotranspiration": {
        "features": BASE_FEATURES + ["Wr", "ActualET_prev", "canopy_cover_prev"],
        "target": "ActualET",
    },
    "water_stress": {
        "features": BASE_FEATURES
        + ["Wr", "ActualET", "WaterStress_prev", "canopy_cover_prev"],
        "target": "WaterStress",
    },
    "yield_response": {
        "features": BASE_FEATURES
        + [
            "Wr",
            "ActualET",
            "WaterStress",
            "DryYield_prev",
            "biomass_prev",
            "canopy_cover_prev",
        ],
        "target": "YieldChange",
    },
}


class AgriShieldModel:
    def __init__(self):

        self.models = {}

        for name in MODULES:
            self.models[name] = HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.05,
                max_leaf_nodes=31,
                early_stopping=False,
                random_state=42,
            )

    def train_module(self, name, data):

        config = MODULES[name]

        valid = data.dropna(subset=[config["target"]])

        X = valid[config["features"]]
        y = valid[config["target"]]

        self.models[name].fit(X, y)

        print(f"Trained {name}: {len(valid)} samples")

    def train(self, data):

        for name in MODULES:
            self.train_module(name, data)

    def predict_module(self, name, data):

        features = MODULES[name]["features"]

        predictions = self.models[name].predict(data[features])

        if name in ["soil_moisture", "evapotranspiration"]:
            predictions = np.maximum(predictions, 0)

        elif name == "water_stress":
            predictions = np.clip(predictions, 0, 1)

        return predictions

    def predict(self, data):

        predictions = data.copy()

        for name, config in MODULES.items():
            predictions[config["target"]] = self.predict_module(name, predictions)

        return predictions

    def evaluate(self, data):

        predictions = self.predict(data)

        metrics = []

        for name, config in MODULES.items():
            target = config["target"]

            valid = data[target].notna()

            actual = data.loc[valid, target]
            predicted = predictions.loc[valid, target]

            metrics.append(
                {
                    "Module": name,
                    "MAE": mean_absolute_error(actual, predicted),
                    "R2": r2_score(actual, predicted),
                }
            )

        return pd.DataFrame(metrics)

    def save(self):

        for name, model in self.models.items():
            joblib.dump(model, MODEL_DIR / f"{name}.joblib")

    def load(self):

        for name in MODULES:
            self.models[name] = joblib.load(MODEL_DIR / f"{name}.joblib")


if __name__ == "__main__":
    data = pd.read_csv("data/prepared_daily.csv")

    train = data[data["Split"] == "train"]
    validation = data[data["Split"] == "validation"]

    model = AgriShieldModel()

    print("\nTRAINING AGRISHIELD MODULES\n")
    model.train(train)

    print("\nVALIDATION RESULTS\n")
    print(model.evaluate(validation).to_string(index=False))

    model.save()

    print("\nAll four models saved successfully.")
