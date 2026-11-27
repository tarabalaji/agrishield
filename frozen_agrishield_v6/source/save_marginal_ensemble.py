import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

OUTPUT = Path("results_v3")

with open(OUTPUT / "marginal_feature_names.json") as file:
    FEATURES = json.load(file)

pairs = pd.read_csv("data/v3_marginal_dataset.csv")

X = pairs[FEATURES]

y = pairs["DeltaUtility"].to_numpy()

weights = 1.0 + 2.0 * pairs["AdjacentTargets"].to_numpy() + 2.0 * (np.abs(y) <= 0.02)

MODELS = {
    "rf": RandomForestRegressor(
        n_estimators=250,
        max_depth=12,
        min_samples_leaf=5,
        max_features=0.7,
        random_state=42,
        n_jobs=-1,
    ),
    "hgb": HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=42,
        early_stopping=False,
    ),
}

print("\nTRAINING MARGINAL ENSEMBLE")

for name, model in MODELS.items():
    start = time.perf_counter()

    model.fit(X, y, sample_weight=weights)

    runtime = time.perf_counter() - start

    joblib.dump(model, OUTPUT / f"marginal_{name}.joblib")

    print(f"{name.upper()} trained | {len(X)} samples | {runtime:.3f}s")

    print(f"Saved marginal_{name}.joblib")

with open(OUTPUT / "gated_bcdr_parameters.json", "w") as file:
    json.dump(
        {
            "threshold": 0.002,
            "water_weight": 0.5,
            "ensemble_rule": "Minimum directional predicted gain",
            "repair_budget": 2,
            "training_samples": len(X),
            "training_contexts": 534,
            "status": "Development prototype",
        },
        file,
        indent=4,
    )

print("\nMARGINAL ENSEMBLE SAVED")
