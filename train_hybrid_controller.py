import json
import time
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUTPUT = Path("results_v5/controller")

GROUPS = ["Region", "Year", "Scenario"]

with open("results_v3/nested/outer_folds.json") as file:
    PILOT_FOLDS = [fold["FoldID"] for fold in json.load(file)]

THRESHOLDS = [0.0, 0.0001, 0.00025, 0.0005, 0.001, 0.002, 0.005]

MODEL_OPTIONS = [
    ("Ridge", {"alpha": 1.0}),
    ("Ridge", {"alpha": 10.0}),
    ("Ridge", {"alpha": 100.0}),
    ("RandomForest", {"max_depth": 3, "min_samples_leaf": 10}),
    ("RandomForest", {"max_depth": 5, "min_samples_leaf": 15}),
    ("RandomForest", {"max_depth": 7, "min_samples_leaf": 20}),
    ("KNN", {"n_neighbors": 10}),
    ("KNN", {"n_neighbors": 25}),
    ("KNN", {"n_neighbors": 50}),
]

with open("results_v3/marginal_feature_names.json") as file:
    PAIR_FEATURES = json.load(file)

CLIMATE_FEATURES = [
    feature
    for feature in PAIR_FEATURES
    if feature not in ["TargetA", "TargetB", "TargetDifference", "TargetMidpoint"]
]


def create_model(name, parameters):

    if name == "Ridge":
        return make_pipeline(StandardScaler(), Ridge(**parameters))

    if name == "RandomForest":
        return RandomForestRegressor(
            n_estimators=150, random_state=42, n_jobs=-1, **parameters
        )

    if name == "KNN":
        return make_pipeline(
            StandardScaler(), KNeighborsRegressor(weights="distance", **parameters)
        )

    raise ValueError(f"Unknown model: {name}")


def load_training_data(fold_dir):

    contexts = pd.read_csv(fold_dir / "inner_contexts.csv")

    decisions = pd.read_csv(fold_dir / "inner_decisions.csv")

    with open(fold_dir / "controller_features.json") as file:
        features = json.load(file)

    configurations = sorted(decisions["Configuration"].unique())

    regrets = decisions.pivot(
        index=GROUPS, columns="Configuration", values="Regret"
    ).reset_index()

    merged = contexts.merge(regrets, on=GROUPS, validate="one_to_one")

    assert len(merged) == len(contexts)

    assert not merged.isna().any().any()

    feature_sets = {
        "Compact": [feature for feature in features if feature not in CLIMATE_FEATURES],
        "Climate": [feature for feature in features if feature in CLIMATE_FEATURES],
        "Full": features,
    }

    X = merged[features]

    Y = merged[configurations].to_numpy()

    assert np.isfinite(X.to_numpy()).all()

    assert np.isfinite(Y).all()

    return merged, configurations, feature_sets


def calculate_objective(regrets, conditions, static_regrets):

    shifted = conditions == "Climate Shift"

    historical = conditions == "Historical"

    shifted_regret = float(regrets[shifted].mean())

    historical_regret = float(regrets[historical].mean())

    static_historical = float(static_regrets[historical].mean())

    historical_penalty = max(0.0, historical_regret - static_historical)

    return {
        "Objective": shifted_regret + historical_penalty,
        "ShiftedRegret": shifted_regret,
        "HistoricalRegret": historical_regret,
        "HistoricalPenalty": historical_penalty,
        "MaxRegret": float(regrets.max()),
    }


def select_fixed_configuration(Y, conditions, configurations):

    static_index = configurations.index("Static")

    static_regrets = Y[:, static_index]

    rankings = []

    for i, configuration in enumerate(configurations):
        metrics = calculate_objective(Y[:, i], conditions, static_regrets)

        rankings.append({"Configuration": configuration, "Index": i, **metrics})

    rankings = pd.DataFrame(rankings)

    rankings = rankings.sort_values(
        ["Objective", "HistoricalPenalty", "MaxRegret", "Configuration"]
    )

    best = rankings.iloc[0]

    return int(best["Index"]), rankings


def select_adaptive(predictions, fixed_indices, threshold):

    predictions = np.maximum(predictions, 0.0)

    rows = np.arange(len(predictions))

    proposed = np.argmin(predictions, axis=1)

    predicted_gain = predictions[rows, fixed_indices] - predictions[rows, proposed]

    accepted = (proposed != fixed_indices) & (predicted_gain > threshold)

    selected = np.where(accepted, proposed, fixed_indices)

    return selected, accepted, predicted_gain


def get_validation_splits(data, scheme):

    group_column = "Year" if scheme == "temporal" else "Region"

    groups = data[group_column]

    n_splits = min(5, groups.nunique())

    splitter = GroupKFold(n_splits=n_splits)

    return list(splitter.split(data, groups=groups))


def generate_oof_predictions(
    data, features, configurations, model_name, parameters, splits
):

    X = data[features]

    Y = data[configurations].to_numpy()

    conditions = data["Condition"].to_numpy()

    predictions = np.full(Y.shape, np.nan)

    fixed_indices = np.full(len(data), -1, dtype=int)

    for train_idx, val_idx in splits:
        model = create_model(model_name, parameters)

        model.fit(X.iloc[train_idx], Y[train_idx])

        predicted = model.predict(X.iloc[val_idx])

        predictions[val_idx] = np.maximum(predicted, 0.0)

        # Select the fallback using only
        # the controller-training partition.

        fixed_index, _ = select_fixed_configuration(
            Y[train_idx], conditions[train_idx], configurations
        )

        fixed_indices[val_idx] = fixed_index

    assert np.isfinite(predictions).all()

    assert (fixed_indices >= 0).all()

    return predictions, fixed_indices


def evaluate_candidate(data, configurations, predictions, fixed_indices, threshold):

    Y = data[configurations].to_numpy()

    conditions = data["Condition"].to_numpy()

    static_index = configurations.index("Static")

    selected, accepted, predicted_gain = select_adaptive(
        predictions, fixed_indices, threshold
    )

    rows = np.arange(len(data))

    regrets = Y[rows, selected]

    fixed_regrets = Y[rows, fixed_indices]

    static_regrets = Y[:, static_index]

    metrics = calculate_objective(regrets, conditions, static_regrets)

    fixed_metrics = calculate_objective(fixed_regrets, conditions, static_regrets)

    shifted = conditions == "Climate Shift"

    historical = conditions == "Historical"

    gain = fixed_regrets - regrets

    metrics.update(
        {
            "FixedObjective": fixed_metrics["Objective"],
            "FixedShiftedRegret": fixed_metrics["ShiftedRegret"],
            "FixedHistoricalRegret": fixed_metrics["HistoricalRegret"],
            "Accepted": int(accepted.sum()),
            "ShiftedAccepted": int(accepted[shifted].sum()),
            "HistoricalAccepted": int(accepted[historical].sum()),
            "Improved": int((gain > 1e-10).sum()),
            "Worsened": int((gain < -1e-10).sum()),
            "Unchanged": int((np.abs(gain) <= 1e-10).sum()),
            "AcceptanceRate": float(accepted.mean()),
        }
    )

    details = data[GROUPS + ["Condition"]].copy()

    details["SelectedConfiguration"] = [configurations[i] for i in selected]

    details["FixedConfiguration"] = [configurations[i] for i in fixed_indices]

    details["Regret"] = regrets

    details["FixedRegret"] = fixed_regrets

    details["StaticRegret"] = static_regrets

    details["Accepted"] = accepted

    details["PredictedGain"] = predicted_gain

    details["ActualGain"] = gain

    return metrics, details


def main():

    start = time.perf_counter()

    summaries = []

    print("\nV5.3 ADAPTIVE CONTROLLER TRAINING")

    print("Model variants:", len(MODEL_OPTIONS))

    print("Feature sets:", 3)

    print("Thresholds:", len(THRESHOLDS))

    for fold_id in PILOT_FOLDS:
        fold_start = time.perf_counter()

        fold_dir = OUTPUT / fold_id

        print(f"\nOUTER FOLD: {fold_id}")

        data, configurations, feature_sets = load_training_data(fold_dir)

        scheme = data["Scheme"].iloc[0]

        splits = get_validation_splits(data, scheme)

        Y = data[configurations].to_numpy()

        conditions = data["Condition"].to_numpy()

        print("Contexts:", len(data))

        print("Configurations:", configurations)

        for name, features in feature_sets.items():
            print(f"{name} features:", len(features))

        fixed_index, fixed_rankings = select_fixed_configuration(
            Y, conditions, configurations
        )

        fixed_name = configurations[fixed_index]

        fixed_rankings.to_csv(fold_dir / "fixed_rankings.csv", index=False)

        rankings = []

        prediction_cache = {}

        combinations = list(product(feature_sets.items(), MODEL_OPTIONS))

        for candidate_id, combination in enumerate(combinations, start=1):
            (feature_name, features), (model_name, parameters) = combination

            candidate_start = time.perf_counter()

            predictions, fixed_indices = generate_oof_predictions(
                data, features, configurations, model_name, parameters, splits
            )

            prediction_cache[candidate_id] = (predictions, fixed_indices)

            for threshold in THRESHOLDS:
                metrics, _ = evaluate_candidate(
                    data, configurations, predictions, fixed_indices, threshold
                )

                rankings.append(
                    {
                        "CandidateID": candidate_id,
                        "Model": model_name,
                        "FeatureSet": feature_name,
                        "FeatureCount": len(features),
                        "Parameters": json.dumps(parameters),
                        "Threshold": threshold,
                        **metrics,
                    }
                )

            print(
                f"  Candidate {candidate_id:02d}"
                f"/{len(combinations)}"
                f" | {model_name}"
                f" | {feature_name}"
                f" | "
                f"{time.perf_counter() - candidate_start:.2f}s"
            )

        rankings = pd.DataFrame(rankings)

        # Conservative tie-breaking:
        # lower regret, fewer overrides,
        # fewer features, higher threshold.

        rankings["RoundedObjective"] = rankings["Objective"].round(12)

        rankings = rankings.sort_values(
            ["RoundedObjective", "Accepted", "FeatureCount", "Threshold"],
            ascending=[True, True, True, False],
        ).reset_index(drop=True)

        best = rankings.iloc[0]

        candidate_id = int(best["CandidateID"])

        best_features = feature_sets[best["FeatureSet"]]

        best_parameters = json.loads(best["Parameters"])

        best_threshold = float(best["Threshold"])

        predictions, fixed_indices = prediction_cache[candidate_id]

        best_metrics, best_details = evaluate_candidate(
            data, configurations, predictions, fixed_indices, best_threshold
        )

        # Compare the selected controller with
        # its cross-validated fixed fallback.

        adaptive_advantage = best_metrics["FixedObjective"] - best_metrics["Objective"]

        adaptive_enabled = adaptive_advantage > 1e-10

        final_model = create_model(best["Model"], best_parameters)

        final_model.fit(data[best_features], Y)

        bundle = {
            "model": final_model,
            "model_name": best["Model"],
            "parameters": best_parameters,
            "features": best_features,
            "feature_set": best["FeatureSet"],
            "configurations": configurations,
            "fixed_configuration": fixed_name,
            "fixed_index": fixed_index,
            "threshold": best_threshold,
            "adaptive_enabled": bool(adaptive_enabled),
        }

        joblib.dump(bundle, fold_dir / "controller.joblib")

        rankings.to_csv(fold_dir / "controller_rankings.csv", index=False)

        best_details.to_csv(fold_dir / "controller_oof_decisions.csv", index=False)

        prediction_frame = data[GROUPS].copy()

        for i, configuration in enumerate(configurations):
            prediction_frame[f"Predicted_{configuration}"] = predictions[:, i]

        prediction_frame.to_csv(
            fold_dir / "controller_oof_predictions.csv", index=False
        )

        summary = {
            "FoldID": fold_id,
            "Scheme": scheme,
            "Contexts": len(data),
            "Model": best["Model"],
            "FeatureSet": best["FeatureSet"],
            "FeatureCount": len(best_features),
            "Threshold": best_threshold,
            "FixedConfiguration": fixed_name,
            "AdaptiveEnabled": bool(adaptive_enabled),
            "AdaptiveObjective": best_metrics["Objective"],
            "FixedObjective": best_metrics["FixedObjective"],
            "AdaptiveShiftedRegret": best_metrics["ShiftedRegret"],
            "FixedShiftedRegret": best_metrics["FixedShiftedRegret"],
            "AdaptiveHistoricalRegret": best_metrics["HistoricalRegret"],
            "FixedHistoricalRegret": best_metrics["FixedHistoricalRegret"],
            "ObjectiveImprovementPercent": 100
            * adaptive_advantage
            / max(best_metrics["FixedObjective"], 1e-12),
            "Accepted": best_metrics["Accepted"],
            "Improved": best_metrics["Improved"],
            "Worsened": best_metrics["Worsened"],
            "RuntimeSeconds": time.perf_counter() - fold_start,
        }

        with open(fold_dir / "controller_parameters.json", "w") as file:
            json.dump(summary, file, indent=2)

        summaries.append(summary)

        print("\nTOP 10 CONTROLLERS")

        print(
            rankings.head(10)[
                [
                    "Model",
                    "FeatureSet",
                    "Threshold",
                    "Objective",
                    "ShiftedRegret",
                    "HistoricalRegret",
                    "Accepted",
                    "Improved",
                    "Worsened",
                ]
            ].to_string(index=False)
        )

        print("\nSELECTED CONTROLLER")

        print(json.dumps(summary, indent=2))

    summary = pd.DataFrame(summaries)

    summary.to_csv(OUTPUT / "controller_training_summary.csv", index=False)

    print("\nFINAL CONTROLLER TRAINING SUMMARY")

    print(
        summary[
            [
                "FoldID",
                "Model",
                "FeatureSet",
                "Threshold",
                "FixedConfiguration",
                "AdaptiveEnabled",
                "AdaptiveShiftedRegret",
                "FixedShiftedRegret",
                "ObjectiveImprovementPercent",
                "Accepted",
                "Improved",
                "Worsened",
            ]
        ].to_string(index=False)
    )

    print("\nMean shifted regret by scheme")

    print(
        summary.groupby("Scheme")[["AdaptiveShiftedRegret", "FixedShiftedRegret"]]
        .mean()
        .to_string()
    )

    print(
        "\nAdaptive controllers enabled:",
        summary["AdaptiveEnabled"].sum(),
        "/",
        len(summary),
    )

    print("Total runtime:", time.perf_counter() - start)

    print("\nV5.3 CONTROLLER TRAINING COMPLETE")


if __name__ == "__main__":
    main()
