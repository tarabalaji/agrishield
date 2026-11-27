import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path("data")
OUTPUT = Path("results_v3")

OUTPUT.mkdir(exist_ok=True)

with open(OUTPUT / "marginal_feature_names.json") as file:
    FEATURES = json.load(file)

pairs = pd.read_csv(DATA / "v3_marginal_dataset.csv")

X = pairs[FEATURES]

y = pairs["DeltaUtility"].to_numpy()

groups = pairs["Year"]

TOLERANCE = 1e-10

# Compare different model architectures.

MODELS = {
    "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=10)),
    "Random Forest": RandomForestRegressor(
        n_estimators=250,
        max_depth=12,
        min_samples_leaf=5,
        max_features=0.7,
        random_state=42,
        n_jobs=-1,
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        min_samples_leaf=10,
        subsample=0.8,
        random_state=42,
    ),
    "HistGradientBoosting": HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=42,
        early_stopping=False,
    ),
}

# Give additional importance to close
# decisions, where prediction errors are
# more likely to change the selected strategy.

weights = 1.0 + 2.0 * pairs["AdjacentTargets"].to_numpy() + 2.0 * (np.abs(y) <= 0.02)

cv = GroupKFold(n_splits=5)

results = []

prediction_records = []

fold_records = []


def calculate_metrics(actual, predicted):

    nonzero = np.abs(actual) > TOLERANCE

    direction_accuracy = (
        np.sign(actual[nonzero]) == np.sign(predicted[nonzero])
    ).mean()

    # Regret from choosing the wrong member
    # of a pair of irrigation strategies.

    pair_regret = np.where((actual > 0) != (predicted > 0), np.abs(actual), 0)

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
        "DirectionAccuracy": direction_accuracy,
        "MeanPairRegret": pair_regret.mean(),
    }


def fit_model(model, X_train, y_train, w_train):

    if hasattr(model, "named_steps"):
        model.fit(X_train, y_train, ridge__sample_weight=w_train)

    else:
        model.fit(X_train, y_train, sample_weight=w_train)

    return model


SUBSETS = {
    "All Pairs": np.ones(len(pairs), dtype=bool),
    "Adjacent Pairs": (pairs["AdjacentTargets"] == 1).to_numpy(),
    "Critical 30-40": ((pairs["TargetA"] == 30) & (pairs["TargetB"] == 40)).to_numpy(),
    "Near-Optimal Transitions": (
        (pairs[["UtilityA", "UtilityB"]].max(axis=1))
        >= (
            pairs.groupby(["Region", "Year", "Scenario"])["UtilityA"]
            .transform("max")
            .combine(
                pairs.groupby(["Region", "Year", "Scenario"])["UtilityB"].transform(
                    "max"
                ),
                np.maximum,
            )
            - 0.02
        )
    ).to_numpy(),
}

print("\nTRAINING MARGINAL UTILITY MODELS")

for name, estimator in MODELS.items():
    print(f"\nMODEL: {name}")

    start = time.perf_counter()

    predictions = np.full(len(pairs), np.nan)

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y, groups=groups), start=1):
        model = clone(estimator)

        train_years = set(groups.iloc[train_idx])

        val_years = set(groups.iloc[val_idx])

        assert train_years.isdisjoint(val_years)

        model = fit_model(model, X.iloc[train_idx], y[train_idx], weights[train_idx])

        fold_predictions = model.predict(X.iloc[val_idx])

        predictions[val_idx] = fold_predictions

        metrics = calculate_metrics(y[val_idx], fold_predictions)

        fold_records.append(
            {
                "Model": name,
                "Fold": fold,
                "ValidationYears": ",".join(map(str, sorted(val_years))),
                **metrics,
            }
        )

        print(
            f"Fold {fold}/5 | "
            f"MAE: {metrics['MAE']:.6f} | "
            f"Direction accuracy: "
            f"{metrics['DirectionAccuracy']:.2%}"
        )

    assert np.isfinite(predictions).all()

    runtime = time.perf_counter() - start

    for subset_name, mask in SUBSETS.items():
        metrics = calculate_metrics(y[mask], predictions[mask])

        results.append(
            {
                "Model": name,
                "Subset": subset_name,
                "Samples": int(mask.sum()),
                **metrics,
                "CVRuntimeSeconds": runtime,
            }
        )

    records = pairs[
        ["Region", "Year", "Scenario", "TargetA", "TargetB", "DeltaUtility"]
    ].copy()

    records["Model"] = name

    records["PredictedDeltaUtility"] = predictions

    records["PredictionError"] = predictions - y

    prediction_records.append(records)

    print(f"Completed in {runtime:.2f}s")


summary = pd.DataFrame(results)

fold_summary = pd.DataFrame(fold_records)

oof_predictions = pd.concat(prediction_records, ignore_index=True)

summary.to_csv(OUTPUT / "marginal_model_comparison.csv", index=False)

fold_summary.to_csv(OUTPUT / "marginal_fold_results.csv", index=False)

oof_predictions.to_csv(OUTPUT / "marginal_oof_predictions.csv", index=False)

for subset_name in SUBSETS:
    print("\n" + "=" * 75)

    print(subset_name.upper())

    print("=" * 75)

    subset = summary[summary["Subset"] == subset_name].sort_values("MeanPairRegret")

    print(subset.to_string(index=False))

# Select a provisional architecture using
# adjacent-pair decision regret.

ranking = summary[summary["Subset"] == "Adjacent Pairs"].sort_values("MeanPairRegret")

best_name = ranking.iloc[0]["Model"]

print("\nPROVISIONAL BEST MODEL:", best_name)

# Train a development-only model for
# subsequent prototyping.

best_model = clone(MODELS[best_name])

best_model = fit_model(best_model, X, y, weights)

joblib.dump(best_model, OUTPUT / "marginal_model.joblib")

with open(OUTPUT / "marginal_model_selection.json", "w") as file:
    json.dump(
        {
            "Model": best_name,
            "SelectionMetric": "Adjacent pair mean regret",
            "TrainingSamples": len(pairs),
            "Features": FEATURES,
            "Validation": "5-fold grouped by year",
            "Status": "Development prototype",
        },
        file,
        indent=4,
    )

print("\nMARGINAL MODEL TRAINING COMPLETE")
