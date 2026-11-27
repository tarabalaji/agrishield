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
from sklearn.model_selection import GroupKFold, cross_val_predict

from seasonal_models import BASE_FEATURES, MODULES

OUTPUT = Path("results_v3/nested")
CACHE = OUTPUT / "baseline_cache"

CACHE.mkdir(parents=True, exist_ok=True)

YIELD = "Dry yield (tonne/ha)"
WATER = "Seasonal irrigation (mm)"

dataset = pd.read_csv(OUTPUT / "indexed_development_data.csv").set_index(
    "RowID", drop=False
)

with open(OUTPUT / "outer_folds.json") as file:
    folds = json.load(file)

with open("results/fine_tuned_hyperparameters.json") as file:
    base_parameters = json.load(file)

with open("results_v3/temporal_feature_names.json") as file:
    TEMPORAL_FEATURES = json.load(file)

FEATURES = list(dict.fromkeys(BASE_FEATURES + TEMPORAL_FEATURES))

assert len(TEMPORAL_FEATURES) == 59

assert all(feature in dataset.columns for feature in FEATURES)


def utility(data):

    return data[YIELD].to_numpy() / 15.0 - 0.5 * data[WATER].to_numpy() / 1000.0


def constrain(target, values):

    if target == "MeanWaterStress":
        return np.clip(values, 0, 1)

    return np.maximum(values, 0)


def fit_modular(training, group_column, temporal=False):

    working = training.copy()

    groups = training[group_column]

    cv = GroupKFold(n_splits=min(5, groups.nunique()))

    trained_modules = {}

    for name, config in MODULES.items():
        features = config["features"].copy()

        if temporal:
            features = list(dict.fromkeys(features + TEMPORAL_FEATURES))

        trained_modules[name] = {}

        X = working[features]

        for target in config["targets"]:
            parameters = base_parameters[name][target].copy()

            parameters.pop("random_state", None)

            model = GradientBoostingRegressor(**parameters, random_state=42)

            y = training[target]

            oof = cross_val_predict(clone(model), X, y, groups=groups, cv=cv)

            model.fit(X, y)

            working[target] = constrain(target, oof)

            trained_modules[name][target] = {"model": model, "features": features}

            print(f"  {name} | {target} trained")

    return {
        "modules": trained_modules,
        "temporal": temporal,
        "group_column": group_column,
    }


def fit_direct_models(training):

    X = training[FEATURES]

    y = utility(training)

    models = {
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

    for name, model in models.items():
        model.fit(X, y)

        print(f"  Direct Utility {name.upper()} trained")

    return {"models": models, "features": FEATURES}


print("\nINFORMATION-MATCHED BASELINE TRAINING")

print("Original features:", len(BASE_FEATURES))

print("Temporal features:", len(TEMPORAL_FEATURES))

print("Combined features:", len(FEATURES))

total_start = time.perf_counter()

for number, fold in enumerate(folds, start=1):
    fold_id = fold["FoldID"]

    folder = CACHE / fold_id

    folder.mkdir(parents=True, exist_ok=True)

    completion = folder / "complete.json"

    required = [
        "standard_full_retraining.joblib",
        "temporal_full_retraining.joblib",
        "direct_utility_models.joblib",
    ]

    if completion.exists() and all((folder / name).exists() for name in required):
        print(f"\nSKIPPING {fold_id}")

        continue

    start = time.perf_counter()

    print(f"\nOUTER FOLD {number}/{len(folds)}: {fold_id}")

    base = dataset.loc[fold["BaseTrainingRows"]].copy()

    adaptation = dataset.loc[fold["AdaptationTrainingRows"]].copy()

    validation = dataset.loc[fold["ValidationRows"]].copy()

    training = pd.concat([base, adaptation], ignore_index=True)

    group_column = "Year" if fold["Scheme"] == "temporal" else "Region"

    assert set(training["RowID"]).isdisjoint(validation["RowID"])

    assert set(training[group_column]).isdisjoint(validation[group_column])

    assert not training.isna().any().any()

    print("Training simulations:", len(training))

    print("Training contexts:", training["ContextID"].nunique())

    print("\nSTANDARD FULL RETRAINING")

    standard_start = time.perf_counter()

    standard = fit_modular(training, group_column, temporal=False)

    standard_runtime = time.perf_counter() - standard_start

    joblib.dump(standard, folder / "standard_full_retraining.joblib")

    print("\nTEMPORAL FULL RETRAINING")

    temporal_start = time.perf_counter()

    temporal = fit_modular(training, group_column, temporal=True)

    temporal_runtime = time.perf_counter() - temporal_start

    joblib.dump(temporal, folder / "temporal_full_retraining.joblib")

    print("\nDIRECT UTILITY MODELS")

    direct_start = time.perf_counter()

    direct = fit_direct_models(training)

    direct_runtime = time.perf_counter() - direct_start

    joblib.dump(direct, folder / "direct_utility_models.joblib")

    runtime = time.perf_counter() - start

    with open(completion, "w") as file:
        json.dump(
            {
                "FoldID": fold_id,
                "Scheme": fold["Scheme"],
                "TrainingRows": len(training),
                "TrainingContexts": int(training["ContextID"].nunique()),
                "OriginalFeatures": len(BASE_FEATURES),
                "TemporalFeatures": len(TEMPORAL_FEATURES),
                "CombinedFeatures": len(FEATURES),
                "StandardRuntimeSeconds": standard_runtime,
                "TemporalRuntimeSeconds": temporal_runtime,
                "DirectRuntimeSeconds": direct_runtime,
                "RuntimeSeconds": runtime,
            },
            file,
            indent=4,
        )

    print(f"\nCOMPLETED {fold_id} | {runtime:.2f}s")


summaries = []

for fold in folds:
    path = CACHE / fold["FoldID"] / "complete.json"

    if path.exists():
        with open(path) as file:
            summaries.append(json.load(file))

summary = pd.DataFrame(summaries)

summary.to_csv(OUTPUT / "nested_baseline_summary.csv", index=False)

print("\nNESTED BASELINE SUMMARY\n")

print(summary.to_string(index=False))

print("\nMEAN TRAINING RUNTIME\n")

print(
    summary.groupby("Scheme")[
        ["StandardRuntimeSeconds", "TemporalRuntimeSeconds", "DirectRuntimeSeconds"]
    ]
    .mean()
    .to_string()
)

print("\nCompleted outer folds:", len(summary))

print("Total baseline pipelines:", len(summary) * 4)

print("Total recorded runtime:", summary["RuntimeSeconds"].sum())

print("Current execution runtime:", time.perf_counter() - total_start)

assert len(summary) == len(folds)

print("\nNESTED BASELINE TRAINING COMPLETE")
