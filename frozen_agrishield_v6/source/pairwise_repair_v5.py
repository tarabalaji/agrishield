import json
import time
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from seasonal_models import MODULES

OUTPUT = Path("results_v5")
OUTPUT.mkdir(exist_ok=True)

NESTED = Path("results_v3/nested")

GROUPS = ["Region", "Year", "Scenario"]

YIELD = "Dry yield (tonne/ha)"
WATER = "Seasonal irrigation (mm)"

TARGETS = [target for config in MODULES.values() for target in config["targets"]]

PILOT_FOLDS = [
    "temporal_2020",
    "temporal_2023",
    "temporal_2024",
    "geographic_california",
    "geographic_nebraska",
    "geographic_texas",
]

STRENGTHS = [0.0, 0.25, 0.5, 0.75, 1.0]

with open("results_v3/marginal_feature_names.json") as file:
    PAIR_FEATURES = json.load(file)

dataset = pd.read_csv(NESTED / "indexed_development_data.csv").set_index(
    "RowID", drop=False
)

with open(NESTED / "outer_folds.json") as file:
    folds = json.load(file)

previous = pd.read_csv(NESTED / "outer_decisions.csv")

pointwise = pd.read_csv(OUTPUT / "pilot_summary.csv")

PHYSICAL_FEATURES = ["MeanSoilWater", "TotalActualET", "MeanWaterStress", YIELD, WATER]

ADDITIONAL_FEATURES = [
    "BaseUtilityA",
    "BaseUtilityB",
    "BaseDeltaUtility",
    "BaseGapA",
    "BaseGapB",
    "AbsoluteBaseDelta",
]

for i in range(len(PHYSICAL_FEATURES)):
    ADDITIONAL_FEATURES.extend(
        [f"PhysicalA_{i}", f"PhysicalB_{i}", f"PhysicalDelta_{i}"]
    )

FEATURES = list(dict.fromkeys(PAIR_FEATURES + ADDITIONAL_FEATURES))


def utility(data):

    return data[YIELD].to_numpy() / 15.0 - 0.5 * data[WATER].to_numpy() / 1000.0


def build_pairs(data, base, training=False):

    working = data.sort_values(GROUPS + ["IrrigationTarget"]).reset_index(drop=True)

    inputs = working.drop(columns=TARGETS, errors="ignore")

    predictions = base.predict(inputs)

    working["BaseUtility"] = utility(predictions)

    for i, column in enumerate(PHYSICAL_FEATURES):
        working[f"Physical_{i}"] = predictions[column].to_numpy()

    if training:
        working["ActualUtility"] = utility(working)

    records = []

    for keys, group in working.groupby(GROUPS, sort=False):
        group = group.reset_index(drop=True)

        assert len(group) == 11

        assert set(group["IrrigationTarget"]) == set(range(0, 101, 10))

        context = group.iloc[0]

        base_best = group["BaseUtility"].max()

        if training:
            actual_best = group["ActualUtility"].max()

        for i, j in combinations(range(11), 2):
            a = group.iloc[i]
            b = group.iloc[j]

            target_a = a["IrrigationTarget"]
            target_b = b["IrrigationTarget"]

            base_delta = b["BaseUtility"] - a["BaseUtility"]

            record = {
                "Region": keys[0],
                "Year": keys[1],
                "Scenario": keys[2],
                "TargetA": target_a,
                "TargetB": target_b,
                "TargetDifference": target_b - target_a,
                "TargetMidpoint": (target_a + target_b) / 2,
                "BaseUtilityA": a["BaseUtility"],
                "BaseUtilityB": b["BaseUtility"],
                "BaseDeltaUtility": base_delta,
                "BaseGapA": base_best - a["BaseUtility"],
                "BaseGapB": base_best - b["BaseUtility"],
                "AbsoluteBaseDelta": abs(base_delta),
            }

            for feature in PAIR_FEATURES:
                if feature not in record:
                    record[feature] = context[feature]

            for k in range(len(PHYSICAL_FEATURES)):
                value_a = a[f"Physical_{k}"]
                value_b = b[f"Physical_{k}"]

                record[f"PhysicalA_{k}"] = value_a

                record[f"PhysicalB_{k}"] = value_b

                record[f"PhysicalDelta_{k}"] = value_b - value_a

            if training:
                actual_delta = b["ActualUtility"] - a["ActualUtility"]

                record["ActualDeltaUtility"] = actual_delta

                record["ResidualDelta"] = actual_delta - base_delta

                record["ActualGapA"] = actual_best - a["ActualUtility"]

                record["ActualGapB"] = actual_best - b["ActualUtility"]

            records.append(record)

    pairs = pd.DataFrame(records)

    assert len(pairs) == (working.groupby(GROUPS).ngroups * 55)

    assert not pairs[FEATURES].isna().any().any()

    return pairs


def train_models(training):

    # Prioritize comparisons between plausible
    # irrigation decisions.

    adjacent = (training["TargetDifference"] == 10).astype(float)

    near_tie = np.exp(-training["ActualDeltaUtility"].abs() / 0.02)

    near_optimal = np.exp(-training[["ActualGapA", "ActualGapB"]].max(axis=1) / 0.03)

    weights = 1.0 + 2.0 * adjacent + 3.0 * near_tie + 4.0 * near_optimal

    models = {
        "RF": RandomForestRegressor(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=5,
            max_features=0.7,
            random_state=42,
            n_jobs=-1,
        ),
        "HGB": HistGradientBoostingRegressor(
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
        start = time.perf_counter()

        model.fit(training[FEATURES], training["ResidualDelta"], sample_weight=weights)

        print(f"{name} training time:", round(time.perf_counter() - start, 2))

    return models


def evaluate_pairs(validation, pairs, correction, model_name, strength, fold):

    working = validation.copy()

    working["ActualUtility"] = utility(working)

    working = working.sort_values(GROUPS + ["IrrigationTarget"])

    pair_data = pairs.copy()

    pair_data["CorrectedDelta"] = pair_data["BaseDeltaUtility"] + strength * correction

    outcome_groups = working.groupby(GROUPS)

    records = []

    for keys, group in pair_data.groupby(GROUPS, sort=False):
        actual = outcome_groups.get_group(keys).set_index("IrrigationTarget")

        targets = sorted(actual.index.tolist())

        target_index = {target: i for i, target in enumerate(targets)}

        matrix = np.zeros((11, 11))

        base_matrix = np.zeros((11, 11))

        for row in group.itertuples(index=False):
            i = target_index[row.TargetA]
            j = target_index[row.TargetB]

            delta = row.CorrectedDelta

            matrix[i, j] = delta
            matrix[j, i] = -delta

            base_delta = row.BaseDeltaUtility

            base_matrix[i, j] = base_delta
            base_matrix[j, i] = -base_delta

        # Project potentially inconsistent pairwise
        # predictions onto a single utility ranking.

        relative_scores = matrix.mean(axis=0)

        base_scores = base_matrix.mean(axis=0)

        selected_target = targets[np.argmax(relative_scores)]

        static_target = targets[np.argmax(base_scores)]

        optimal_target = actual["ActualUtility"].idxmax()

        selected = actual.loc[selected_target]

        optimal_utility = actual.loc[optimal_target, "ActualUtility"]

        static_utility = actual.loc[static_target, "ActualUtility"]

        regret = optimal_utility - selected["ActualUtility"]

        static_regret = optimal_utility - static_utility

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
                "Model": model_name,
                "Strength": strength,
                "OptimalTarget": optimal_target,
                "SelectedTarget": selected_target,
                "StaticTarget": static_target,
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

print("\nV5.2 PAIRWISE RESIDUAL REPAIR")

print("Pairwise features:", len(FEATURES))

for fold in folds:
    fold_id = fold["FoldID"]

    if fold_id not in PILOT_FOLDS:
        continue

    fold_start = time.perf_counter()

    print(f"\nFOLD: {fold_id}")

    base = joblib.load(NESTED / "repair_cache" / fold_id / "base_model.joblib")

    adaptation = dataset.loc[fold["AdaptationTrainingRows"]].copy()

    validation = dataset.loc[fold["ValidationRows"]].copy()

    group_column = "Year" if fold["Scheme"] == "temporal" else "Region"

    assert set(adaptation[group_column]).isdisjoint(validation[group_column])

    training_pairs = build_pairs(adaptation, base, training=True)

    validation_pairs = build_pairs(validation, base, training=False)

    assert "ResidualDelta" not in (validation_pairs.columns)

    print("Training pairs:", len(training_pairs))

    print("Validation pairs:", len(validation_pairs))

    models = train_models(training_pairs)

    corrections = {
        name: model.predict(validation_pairs[FEATURES])
        for name, model in models.items()
    }

    corrections["Ensemble"] = (corrections["RF"] + corrections["HGB"]) / 2

    for model_name, correction in corrections.items():
        assert np.isfinite(correction).all()

        for strength in STRENGTHS:
            result = evaluate_pairs(
                validation, validation_pairs, correction, model_name, strength, fold
            )

            all_results.append(result)

            shifted = result[result["Condition"] == "Climate Shift"]

            print(
                f"{model_name:10s}"
                f" | Strength {strength:.2f}"
                f" | Regret: "
                f"{shifted['Regret'].mean():.8f}"
                f" | Improved: "
                f"{(shifted['Gain'] > 1e-10).sum()}"
                f" | Worsened: "
                f"{(shifted['Gain'] < -1e-10).sum()}"
            )

    joblib.dump(
        {"models": models, "features": FEATURES},
        OUTPUT / f"{fold_id}_pairwise_repair.joblib",
    )

    print("Fold runtime:", round(time.perf_counter() - fold_start, 2))


results = pd.concat(all_results, ignore_index=True)

assert not results.isna().any().any()

assert (results["Regret"] >= -1e-10).all()

zero = results[results["Strength"] == 0]

assert np.allclose(zero["Regret"], zero["StaticRegret"])

# Verify that zero repair strength reproduces
# the original static baseline's regret.

static = previous[previous["Method"] == "Static"][
    ["FoldID"] + GROUPS + ["Regret"]
].rename(columns={"Regret": "ReferenceRegret"})

zero_check = zero.merge(static, on=["FoldID"] + GROUPS, validate="many_to_one")

assert len(zero_check) == len(zero)

assert np.allclose(zero_check["Regret"], zero_check["ReferenceRegret"], atol=1e-10)

results["Improved"] = results["Gain"] > 1e-10

results["Worsened"] = results["Gain"] < -1e-10

summary = results.groupby(
    ["Scheme", "Condition", "Model", "Strength"], as_index=False
).agg(
    Contexts=("Regret", "size"),
    MeanRegret=("Regret", "mean"),
    MaxRegret=("Regret", "max"),
    StaticRegret=("StaticRegret", "mean"),
    MeanYield=("SelectedYield", "mean"),
    MeanWater=("SelectedWater", "mean"),
    Improved=("Improved", "sum"),
    Worsened=("Worsened", "sum"),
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

results.to_csv(OUTPUT / "pairwise_pilot_decisions.csv", index=False)

summary.to_csv(OUTPUT / "pairwise_pilot_summary.csv", index=False)

comparison.to_csv(OUTPUT / "pairwise_pilot_baselines.csv", index=False)

print("\nV5.2 PILOT RESULTS")

for scheme in ["temporal", "geographic"]:
    for condition in ["Climate Shift", "Historical"]:
        print(f"\n{scheme.upper()} — {condition}")

        print("\nPAIRWISE RESIDUAL REPAIR")

        print(
            summary[(summary["Scheme"] == scheme) & (summary["Condition"] == condition)]
            .sort_values("MeanRegret")
            .to_string(index=False)
        )

        print("\nPOINTWISE RESIDUAL REPAIR")

        print(
            pointwise[
                (pointwise["Scheme"] == scheme) & (pointwise["Condition"] == condition)
            ]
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

print("\nZero-strength equivalence: PASSED")

print("Total decisions:", len(results))

print("Total runtime:", time.perf_counter() - start)

print("\nV5.2 PILOT COMPLETE")
