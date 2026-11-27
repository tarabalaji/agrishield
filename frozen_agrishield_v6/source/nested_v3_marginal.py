import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GroupKFold

OUTPUT = Path("results_v3/nested")
CACHE = OUTPUT / "marginal_cache"

CACHE.mkdir(parents=True, exist_ok=True)

GROUPS = ["Region", "Year", "Scenario"]

PAIR_KEYS = GROUPS + ["TargetA", "TargetB"]

dataset = pd.read_csv(OUTPUT / "indexed_development_data.csv").set_index(
    "RowID", drop=False
)

pairs = pd.read_csv("data/v3_marginal_dataset.csv")

with open(OUTPUT / "outer_folds.json") as file:
    folds = json.load(file)

with open("results_v3/marginal_feature_names.json") as file:
    FEATURES = json.load(file)


def create_models():

    return {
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


def get_pairs(context_data):

    contexts = context_data[GROUPS].drop_duplicates()

    selected = pairs.merge(contexts, on=GROUPS, how="inner", validate="many_to_one")

    assert len(selected) == len(contexts) * 55

    return selected.reset_index(drop=True)


def fit_models(training):

    X = training[FEATURES]

    y = training["DeltaUtility"].to_numpy()

    weights = (
        1.0 + 2.0 * training["AdjacentTargets"].to_numpy() + 2.0 * (np.abs(y) <= 0.02)
    )

    models = create_models()

    for model in models.values():
        model.fit(X, y, sample_weight=weights)

    return models


def predict_pairs(models, validation):

    results = validation[PAIR_KEYS + ["DeltaUtility", "AdjacentTargets"]].copy()

    X = validation[FEATURES]

    for name, model in models.items():
        results[f"{name.upper()}_Prediction"] = model.predict(X)

    results["Ensemble_Prediction"] = (
        results["RF_Prediction"] + results["HGB_Prediction"]
    ) / 2

    return results


total_start = time.perf_counter()

print("\nNESTED V3 MARGINAL TRAINING")

for number, fold in enumerate(folds, start=1):
    fold_id = fold["FoldID"]

    folder = CACHE / fold_id

    folder.mkdir(parents=True, exist_ok=True)

    completion = folder / "complete.json"

    required = [
        "marginal_rf.joblib",
        "marginal_hgb.joblib",
        "inner_marginal_predictions.csv",
    ]

    if completion.exists() and all((folder / name).exists() for name in required):
        print(f"\nSKIPPING {fold_id}")

        continue

    start = time.perf_counter()

    print(f"\nOUTER FOLD {number}/{len(folds)}: {fold_id}")

    base = dataset.loc[fold["BaseTrainingRows"]].copy().reset_index(drop=True)

    adaptation = (
        dataset.loc[fold["AdaptationTrainingRows"]].copy().reset_index(drop=True)
    )

    outer_validation = dataset.loc[fold["ValidationRows"]].copy().reset_index(drop=True)

    group_column = "Year" if fold["Scheme"] == "temporal" else "Region"

    outer_groups = set(outer_validation[group_column])

    assert outer_groups.isdisjoint(base[group_column])

    assert outer_groups.isdisjoint(adaptation[group_column])

    splitter = GroupKFold(n_splits=5)

    inner_records = []

    for inner_number, (train_index, validation_index) in enumerate(
        splitter.split(adaptation, groups=adaptation[group_column]), start=1
    ):
        inner_train = adaptation.iloc[train_index].copy()

        inner_validation = adaptation.iloc[validation_index].copy()

        held_out = set(inner_validation[group_column])

        assert held_out.isdisjoint(inner_train[group_column])

        # Exclude inner held-out locations
        # from historical training as well.

        inner_base = base[~base[group_column].isin(held_out)].copy()

        training_data = pd.concat([inner_base, inner_train], ignore_index=True)

        assert held_out.isdisjoint(training_data[group_column])

        training_pairs = get_pairs(training_data)

        validation_pairs = get_pairs(inner_validation)

        assert held_out.isdisjoint(training_pairs[group_column])

        models = fit_models(training_pairs)

        predictions = predict_pairs(models, validation_pairs)

        predictions["InnerFold"] = inner_number

        inner_records.append(predictions)

        print(
            f"Inner fold {inner_number}/5"
            f" | Train pairs: {len(training_pairs)}"
            f" | Validation pairs: "
            f"{len(validation_pairs)}"
        )

    inner_results = pd.concat(inner_records, ignore_index=True)

    expected = adaptation[GROUPS].drop_duplicates().shape[0] * 55

    assert len(inner_results) == expected

    assert not inner_results.duplicated(PAIR_KEYS).any()

    assert not inner_results.isna().any().any()

    inner_results.to_csv(folder / "inner_marginal_predictions.csv", index=False)

    # Refit the final outer ensemble using
    # all permitted outer training contexts.

    final_training = pd.concat([base, adaptation], ignore_index=True)

    final_pairs = get_pairs(final_training)

    assert outer_groups.isdisjoint(final_pairs[group_column])

    final_models = fit_models(final_pairs)

    for name, model in final_models.items():
        joblib.dump(model, folder / f"marginal_{name}.joblib")

    actual = inner_results["DeltaUtility"].to_numpy()

    nonzero = np.abs(actual) > 1e-10

    metrics = {}

    for name in ["RF", "HGB", "Ensemble"]:
        predicted = inner_results[f"{name}_Prediction"].to_numpy()

        metrics[f"{name}_MAE"] = float(np.abs(actual - predicted).mean())

        metrics[f"{name}_DirectionAccuracy"] = float(
            (np.sign(actual[nonzero]) == np.sign(predicted[nonzero])).mean()
        )

    runtime = time.perf_counter() - start

    with open(completion, "w") as file:
        json.dump(
            {
                "FoldID": fold_id,
                "Scheme": fold["Scheme"],
                "InnerFolds": 5,
                "InnerPredictions": len(inner_results),
                "FinalTrainingPairs": len(final_pairs),
                "RuntimeSeconds": runtime,
                **metrics,
            },
            file,
            indent=4,
        )

    print(f"COMPLETED {fold_id} | {runtime:.2f}s")


summaries = []

for fold in folds:
    path = CACHE / fold["FoldID"] / "complete.json"

    if path.exists():
        with open(path) as file:
            summaries.append(json.load(file))

summary = pd.DataFrame(summaries)

summary.to_csv(OUTPUT / "nested_marginal_summary.csv", index=False)

print("\nNESTED MARGINAL SUMMARY\n")

print(summary.to_string(index=False))

print("\nMEAN INNER FOLD METRICS\n")

print(
    summary.groupby("Scheme")[
        [
            "RF_MAE",
            "HGB_MAE",
            "Ensemble_MAE",
            "RF_DirectionAccuracy",
            "HGB_DirectionAccuracy",
            "Ensemble_DirectionAccuracy",
        ]
    ]
    .mean()
    .to_string()
)

print("\nCompleted outer folds:", len(summary))

print("Total inner pair predictions:", summary["InnerPredictions"].sum())

print("Total recorded runtime:", summary["RuntimeSeconds"].sum())

print("Current execution runtime:", time.perf_counter() - total_start)

print("\nNESTED MARGINAL TRAINING COMPLETE")
