import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from seasonal_models import BASE_FEATURES, MODULES

OUTPUT = Path("results_v5")
OUTPUT.mkdir(exist_ok=True)

NESTED = Path("results_v3/nested")

GROUPS = ["Region", "Year", "Scenario"]

YIELD = "Dry yield (tonne/ha)"
WATER = "Seasonal irrigation (mm)"

TARGETS = [target for config in MODULES.values() for target in config["targets"]]

with open("results_v3/temporal_feature_names.json") as file:
    TEMPORAL_FEATURES = json.load(file)

dataset = pd.read_csv(NESTED / "indexed_development_data.csv").set_index(
    "RowID", drop=False
)

with open(NESTED / "outer_folds.json") as file:
    folds = json.load(file)

previous = pd.read_csv(NESTED / "outer_decisions.csv")

FEATURES = list(
    dict.fromkeys(
        BASE_FEATURES
        + TEMPORAL_FEATURES
        + [
            "PredictedSoilWater",
            "PredictedET",
            "PredictedStress",
            "PredictedYield",
            "PredictedWater",
            "BaseUtility",
            "RelativeBaseUtility",
            "BaseUtilityGap",
        ]
    )
)

STRENGTHS = [0.0, 0.25, 0.5, 0.75, 1.0]

# Small exploratory subset before scaling.

PILOT_FOLDS = [
    "temporal_2020",
    "temporal_2023",
    "temporal_2024",
    "geographic_california",
    "geographic_nebraska",
    "geographic_texas",
]


def utility(data):

    return data[YIELD].to_numpy() / 15.0 - 0.5 * data[WATER].to_numpy() / 1000.0


def prepare_features(data, base):

    working = data.copy().reset_index(drop=True)

    inputs = working.drop(columns=TARGETS, errors="ignore")

    predicted = base.predict(inputs)

    features = inputs.copy()

    features["PredictedSoilWater"] = predicted["MeanSoilWater"].to_numpy()

    features["PredictedET"] = predicted["TotalActualET"].to_numpy()

    features["PredictedStress"] = predicted["MeanWaterStress"].to_numpy()

    features["PredictedYield"] = predicted[YIELD].to_numpy()

    features["PredictedWater"] = predicted[WATER].to_numpy()

    features["BaseUtility"] = utility(predicted)

    grouped = features.groupby(GROUPS)["BaseUtility"]

    features["RelativeBaseUtility"] = features["BaseUtility"] - grouped.transform(
        "mean"
    )

    features["BaseUtilityGap"] = grouped.transform("max") - features["BaseUtility"]

    return features


def prepare_training(data, base):

    features = prepare_features(data, base)

    features["ActualUtility"] = utility(data)

    features["UtilityResidual"] = features["ActualUtility"] - features["BaseUtility"]

    features["CenteredResidual"] = features["UtilityResidual"] - features.groupby(
        GROUPS
    )["UtilityResidual"].transform("mean")

    features["ActualUtilityGap"] = (
        features.groupby(GROUPS)["ActualUtility"].transform("max")
        - features["ActualUtility"]
    )

    return features


def train_repair(training):

    # Emphasize alternatives close to the
    # optimal decision.

    weights = 1.0 + 4.0 * np.exp(-training["ActualUtilityGap"] / 0.02)

    model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=42,
        early_stopping=False,
    )

    model.fit(training[FEATURES], training["CenteredResidual"], sample_weight=weights)

    return model


def evaluate(validation, features, correction, strength, fold):

    working = validation.copy().reset_index(drop=True)

    working["ActualUtility"] = utility(working)

    working["BaseUtility"] = features["BaseUtility"].to_numpy()

    working["RepairedUtility"] = working["BaseUtility"] + strength * correction

    records = []

    for keys, group in working.groupby(GROUPS):
        optimal = group.loc[group["ActualUtility"].idxmax()]

        selected = group.loc[group["RepairedUtility"].idxmax()]

        static = group.loc[group["BaseUtility"].idxmax()]

        regret = optimal["ActualUtility"] - selected["ActualUtility"]

        static_regret = optimal["ActualUtility"] - static["ActualUtility"]

        records.append(
            {
                "FoldID": fold["FoldID"],
                "Scheme": fold["Scheme"],
                "Region": keys[0],
                "Year": keys[1],
                "Scenario": keys[2],
                "Condition": (
                    "Historical" if keys[2] == "historical" else "Climate Shift"
                ),
                "Strength": strength,
                "OptimalTarget": optimal["IrrigationTarget"],
                "SelectedTarget": selected["IrrigationTarget"],
                "StaticTarget": static["IrrigationTarget"],
                "SelectedYield": selected[YIELD],
                "SelectedWater": selected[WATER],
                "Regret": regret,
                "StaticRegret": static_regret,
                "Gain": static_regret - regret,
            }
        )

    return pd.DataFrame(records)


all_results = []

start = time.perf_counter()

print("\nV5 DECISION-FOCUSED REPAIR PILOT")

print("Repair features:", len(FEATURES))

for fold in folds:
    fold_id = fold["FoldID"]

    if fold_id not in PILOT_FOLDS:
        continue

    print(f"\nFOLD: {fold_id}")

    fold_start = time.perf_counter()

    base = joblib.load(NESTED / "repair_cache" / fold_id / "base_model.joblib")

    adaptation = dataset.loc[fold["AdaptationTrainingRows"]].copy()

    validation = dataset.loc[fold["ValidationRows"]].copy()

    assert set(adaptation["RowID"]).isdisjoint(validation["RowID"])

    group_column = "Year" if fold["Scheme"] == "temporal" else "Region"

    assert set(adaptation[group_column]).isdisjoint(validation[group_column])

    training = prepare_training(adaptation, base)

    model = train_repair(training)

    features = prepare_features(validation, base)

    correction = model.predict(features[FEATURES])

    assert np.isfinite(correction).all()

    print("Training rows:", len(training))

    print("Validation rows:", len(validation))

    print("Mean absolute correction:", np.abs(correction).mean())

    for strength in STRENGTHS:
        result = evaluate(validation, features, correction, strength, fold)

        all_results.append(result)

        shifted = result[result["Condition"] == "Climate Shift"]

        print(
            f"Strength {strength:.2f}"
            f" | Regret: "
            f"{shifted['Regret'].mean():.8f}"
            f" | Improved: "
            f"{(shifted['Gain'] > 1e-10).sum()}"
            f" | Worsened: "
            f"{(shifted['Gain'] < -1e-10).sum()}"
        )

    joblib.dump(
        {"model": model, "features": FEATURES},
        OUTPUT / f"{fold_id}_decision_repair.joblib",
    )

    print("Runtime:", round(time.perf_counter() - fold_start, 2))


results = pd.concat(all_results, ignore_index=True)

assert not results.isna().any().any()

assert (results["Regret"] >= -1e-10).all()

zero = results[results["Strength"] == 0]

assert np.allclose(zero["Regret"], zero["StaticRegret"])

summary = results.groupby(["Scheme", "Condition", "Strength"], as_index=False).agg(
    Contexts=("Regret", "size"),
    MeanRegret=("Regret", "mean"),
    MaxRegret=("Regret", "max"),
    StaticRegret=("StaticRegret", "mean"),
    MeanYield=("SelectedYield", "mean"),
    MeanWater=("SelectedWater", "mean"),
)

summary["ReductionVsStaticPercent"] = (
    100
    * (summary["StaticRegret"] - summary["MeanRegret"])
    / summary["StaticRegret"].clip(lower=1e-12)
)

comparison = (
    previous[previous["FoldID"].isin(PILOT_FOLDS)]
    .groupby(["Scheme", "Condition", "Method"], as_index=False)
    .agg(
        Contexts=("Regret", "size"),
        MeanRegret=("Regret", "mean"),
        MaxRegret=("Regret", "max"),
    )
)

results.to_csv(OUTPUT / "pilot_decisions.csv", index=False)

summary.to_csv(OUTPUT / "pilot_summary.csv", index=False)

comparison.to_csv(OUTPUT / "pilot_baselines.csv", index=False)

print("\nV5 PILOT RESULTS")

for scheme in ["temporal", "geographic"]:
    for condition in ["Climate Shift", "Historical"]:
        print(f"\n{scheme.upper()} — {condition}")

        print("\nDECISION-FOCUSED REPAIR")

        print(
            summary[(summary["Scheme"] == scheme) & (summary["Condition"] == condition)]
            .sort_values("MeanRegret")
            .to_string(index=False)
        )

        print("\nMATCHED BASELINES")

        print(
            comparison[
                (comparison["Scheme"] == scheme)
                & (comparison["Condition"] == condition)
            ]
            .sort_values("MeanRegret")
            .to_string(index=False)
        )

print("\nTotal runtime:", time.perf_counter() - start)

print("\nV5 PILOT COMPLETE")
