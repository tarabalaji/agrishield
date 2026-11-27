import json
import time
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from seasonal_models import MODULES

OUTPUT = Path("results_v5")
NESTED = Path("results_v3/nested")

GROUPS = ["Region", "Year", "Scenario"]

YIELD = "Dry yield (tonne/ha)"
WATER = "Seasonal irrigation (mm)"

TARGETS = [target for config in MODULES.values() for target in config["targets"]]

PHYSICAL_FEATURES = ["MeanSoilWater", "TotalActualET", "MeanWaterStress", YIELD, WATER]

PILOT_FOLDS = [
    "temporal_2020",
    "temporal_2023",
    "temporal_2024",
    "geographic_california",
    "geographic_nebraska",
    "geographic_texas",
]

WEIGHTS = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0]

with open("results_v3/marginal_feature_names.json") as file:
    PAIR_FEATURES = json.load(file)

with open(NESTED / "outer_folds.json") as file:
    folds = json.load(file)

dataset = pd.read_csv(NESTED / "indexed_development_data.csv").set_index(
    "RowID", drop=False
)


def utility(data):

    return data[YIELD].to_numpy() / 15.0 - 0.5 * data[WATER].to_numpy() / 1000.0


def build_pairs(data, base):

    working = data.sort_values(GROUPS + ["IrrigationTarget"]).reset_index(drop=True)

    inputs = working.drop(columns=TARGETS, errors="ignore")

    predictions = base.predict(inputs)

    working["BaseUtility"] = utility(predictions)

    for i, column in enumerate(PHYSICAL_FEATURES):
        working[f"Physical_{i}"] = predictions[column].to_numpy()

    records = []

    for keys, group in working.groupby(GROUPS, sort=False):
        group = group.reset_index(drop=True)

        assert len(group) == 11

        assert set(group["IrrigationTarget"]) == set(range(0, 101, 10))

        context = group.iloc[0]

        base_best = group["BaseUtility"].max()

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

            records.append(record)

    pairs = pd.DataFrame(records)

    assert len(pairs) == (working.groupby(GROUPS).ngroups * 55)

    return pairs


def ensemble_predict(bundle, pairs):

    features = bundle["features"]

    models = bundle["models"]

    prediction = (
        models["RF"].predict(pairs[features]) + models["HGB"].predict(pairs[features])
    ) / 2

    assert np.isfinite(prediction).all()

    return prediction


def pairwise_scores(group, column):

    matrix = np.zeros((11, 11))

    for row in group.itertuples(index=False):
        i = int(row.TargetA / 10)
        j = int(row.TargetB / 10)

        delta = getattr(row, column)

        matrix[i, j] = delta
        matrix[j, i] = -delta

    return matrix.mean(axis=0)


def evaluate_scores(scores, actual, fold, keys, method, repair_weight, static_weight):

    targets = np.arange(0, 101, 10)

    selected_target = targets[np.argmax(scores)]

    selected = actual.loc[selected_target]

    optimal_target = actual["ActualUtility"].idxmax()

    optimal_utility = actual.loc[optimal_target, "ActualUtility"]

    regret = optimal_utility - selected["ActualUtility"]

    return {
        "FoldID": fold["FoldID"],
        "Scheme": fold["Scheme"],
        "Region": keys[0],
        "Year": keys[1],
        "Scenario": keys[2],
        "Condition": ("Historical" if keys[2] == "historical" else "Climate Shift"),
        "Method": method,
        "RepairWeight": repair_weight,
        "StaticWeight": static_weight,
        "DirectWeight": (1.0 - repair_weight - static_weight),
        "OptimalTarget": optimal_target,
        "SelectedTarget": selected_target,
        "SelectedYield": selected[YIELD],
        "SelectedWater": selected[WATER],
        "Regret": max(0.0, regret),
    }


all_results = []
score_records = []

start = time.perf_counter()

print("\nV5.3 HYBRID FEASIBILITY")

for fold in folds:
    fold_id = fold["FoldID"]

    if fold_id not in PILOT_FOLDS:
        continue

    print(f"\nFOLD: {fold_id}")

    base = joblib.load(NESTED / "repair_cache" / fold_id / "base_model.joblib")

    repair_bundle = joblib.load(OUTPUT / f"{fold_id}_pairwise_repair.joblib")

    direct_bundle = joblib.load(OUTPUT / f"{fold_id}_direct_climate_only.joblib")

    validation = dataset.loc[fold["ValidationRows"]].copy()

    validation["ActualUtility"] = utility(validation)

    pairs = build_pairs(validation, base)

    residual = ensemble_predict(repair_bundle, pairs)

    direct = ensemble_predict(direct_bundle, pairs)

    pairs["StaticDelta"] = pairs["BaseDeltaUtility"]

    pairs["RepairDelta"] = pairs["BaseDeltaUtility"] + residual

    pairs["DirectDelta"] = direct

    actual_groups = validation.groupby(GROUPS)

    fold_results = []

    for keys, group in pairs.groupby(GROUPS, sort=False):
        actual = actual_groups.get_group(keys).set_index("IrrigationTarget")

        static_scores = pairwise_scores(group, "StaticDelta")

        repair_scores = pairwise_scores(group, "RepairDelta")

        direct_scores = pairwise_scores(group, "DirectDelta")

        for i, target in enumerate(range(0, 101, 10)):
            score_records.append(
                {
                    "FoldID": fold_id,
                    "Scheme": fold["Scheme"],
                    "Region": keys[0],
                    "Year": keys[1],
                    "Scenario": keys[2],
                    "IrrigationTarget": target,
                    "StaticScore": static_scores[i],
                    "RepairScore": repair_scores[i],
                    "DirectScore": direct_scores[i],
                    "ActualUtility": actual.loc[target, "ActualUtility"],
                }
            )

        # Two-model blending.

        for weight in WEIGHTS:
            scores = weight * repair_scores + (1.0 - weight) * direct_scores

            result = evaluate_scores(
                scores, actual, fold, keys, "Repair-Direct Blend", weight, 0.0
            )

            fold_results.append(result)

        # Three-model blending, including static
        # predictions for conservative adaptation.

        for repair_units in range(11):
            for static_units in range(11 - repair_units):
                repair_weight = repair_units / 10

                static_weight = static_units / 10

                direct_weight = 1.0 - repair_weight - static_weight

                scores = (
                    repair_weight * repair_scores
                    + static_weight * static_scores
                    + direct_weight * direct_scores
                )

                result = evaluate_scores(
                    scores,
                    actual,
                    fold,
                    keys,
                    "Three-Way Blend",
                    repair_weight,
                    static_weight,
                )

                fold_results.append(result)

    fold_results = pd.DataFrame(fold_results)

    all_results.append(fold_results)

    shifted = fold_results[fold_results["Condition"] == "Climate Shift"]

    ranking = (
        shifted.groupby(["Method", "RepairWeight", "StaticWeight"], as_index=False)[
            "Regret"
        ]
        .mean()
        .sort_values("Regret")
    )

    print("\nBest five configurations:")

    print(ranking.head(5).to_string(index=False))


results = pd.concat(all_results, ignore_index=True)

scores = pd.DataFrame(score_records)

assert not results.isna().any().any()

assert (results["Regret"] >= 0).all()

assert np.allclose(
    results["RepairWeight"] + results["StaticWeight"] + results["DirectWeight"], 1.0
)

# Reproduce the two original architectures.

reference = pd.read_csv(OUTPUT / "ablation_decisions.csv")

for name, weight in [("Full V5.2", 1.0), ("Direct Climate Only", 0.0)]:
    expected = reference[
        (reference["Configuration"] == name) & (reference["Strength"] == 1.0)
    ][["FoldID"] + GROUPS + ["Regret"]].rename(columns={"Regret": "ReferenceRegret"})

    observed = results[
        (results["Method"] == "Repair-Direct Blend")
        & (results["RepairWeight"] == weight)
    ]

    check = observed.merge(expected, on=["FoldID"] + GROUPS, validate="one_to_one")

    assert len(check) == len(observed)

    assert np.allclose(check["Regret"], check["ReferenceRegret"], atol=1e-10, rtol=0)

    print(f"{name} reproduction: PASSED")


summary = results.groupby(
    ["Scheme", "Condition", "Method", "RepairWeight", "StaticWeight"], as_index=False
).agg(
    Contexts=("Regret", "size"),
    MeanRegret=("Regret", "mean"),
    MaxRegret=("Regret", "max"),
    MeanYield=("SelectedYield", "mean"),
    MeanWater=("SelectedWater", "mean"),
)


# Oracle analysis: hindsight selection of the
# best configuration for each context.

CONTEXT_KEYS = ["FoldID"] + GROUPS

two_way = results[results["Method"] == "Repair-Direct Blend"].copy()

three_way = results[results["Method"] == "Three-Way Blend"].copy()

endpoints = two_way[two_way["RepairWeight"].isin([0.0, 1.0])].copy()

static = three_way[
    (three_way["RepairWeight"] == 0.0) & (three_way["StaticWeight"] == 1.0)
].copy()

oracle_candidates = {
    "Repair Only": two_way[two_way["RepairWeight"] == 1.0],
    "Direct Only": two_way[two_way["RepairWeight"] == 0.0],
    "Static Only": static,
    "Endpoint Oracle": endpoints,
    "Three-Endpoint Oracle": pd.concat([endpoints, static], ignore_index=True),
    "Two-Way Blend Oracle": two_way,
    "Three-Way Blend Oracle": three_way,
}

oracle_results = []

for name, candidates in oracle_candidates.items():
    best = (
        candidates.sort_values(
            ["Regret", "StaticWeight", "RepairWeight"], ascending=[True, False, True]
        )
        .drop_duplicates(CONTEXT_KEYS)
        .copy()
    )

    best["OracleMethod"] = name

    oracle_results.append(best)

oracle_results = pd.concat(oracle_results, ignore_index=True)

oracle_summary = oracle_results.groupby(
    ["Scheme", "Condition", "OracleMethod"], as_index=False
).agg(
    Contexts=("Regret", "size"),
    MeanRegret=("Regret", "mean"),
    MaxRegret=("Regret", "max"),
    MeanYield=("SelectedYield", "mean"),
    MeanWater=("SelectedWater", "mean"),
)


# Determine whether the two main models
# genuinely offer complementary decisions.

comparison = (
    two_way[two_way["RepairWeight"].isin([0.0, 1.0])]
    .pivot(
        index=CONTEXT_KEYS + ["Scheme", "Condition"],
        columns="RepairWeight",
        values="Regret",
    )
    .reset_index()
)

comparison = comparison.rename(columns={0.0: "DirectRegret", 1.0: "RepairRegret"})

comparison["RepairBetter"] = (
    comparison["RepairRegret"] < comparison["DirectRegret"] - 1e-10
)

comparison["DirectBetter"] = (
    comparison["DirectRegret"] < comparison["RepairRegret"] - 1e-10
)

comparison["Tied"] = ~comparison["RepairBetter"] & ~comparison["DirectBetter"]

complementarity = comparison.groupby(["Scheme", "Condition"], as_index=False).agg(
    Contexts=("RepairRegret", "size"),
    RepairBetter=("RepairBetter", "sum"),
    DirectBetter=("DirectBetter", "sum"),
    Tied=("Tied", "sum"),
    RepairMeanRegret=("RepairRegret", "mean"),
    DirectMeanRegret=("DirectRegret", "mean"),
)


results.to_csv(OUTPUT / "hybrid_feasibility_decisions.csv", index=False)

summary.to_csv(OUTPUT / "hybrid_feasibility_summary.csv", index=False)

scores.to_csv(OUTPUT / "hybrid_candidate_scores.csv", index=False)

oracle_results.to_csv(OUTPUT / "hybrid_oracle_decisions.csv", index=False)

oracle_summary.to_csv(OUTPUT / "hybrid_oracle_summary.csv", index=False)

complementarity.to_csv(OUTPUT / "hybrid_complementarity.csv", index=False)


print("\nV5.3 HYBRID FEASIBILITY RESULTS")

for scheme in ["temporal", "geographic"]:
    for condition in ["Climate Shift", "Historical"]:
        print(f"\n{scheme.upper()} — {condition}")

        subset = summary[
            (summary["Scheme"] == scheme) & (summary["Condition"] == condition)
        ]

        print("\nTWO-WAY BLENDING")

        print(
            subset[subset["Method"] == "Repair-Direct Blend"][
                ["RepairWeight", "MeanRegret", "MaxRegret", "MeanYield", "MeanWater"]
            ]
            .sort_values("MeanRegret")
            .to_string(index=False)
        )

        print("\nBEST THREE-WAY CONFIGURATIONS")

        print(
            subset[subset["Method"] == "Three-Way Blend"][
                ["RepairWeight", "StaticWeight", "MeanRegret", "MaxRegret"]
            ]
            .sort_values("MeanRegret")
            .head(10)
            .to_string(index=False)
        )

        print("\nORACLE ANALYSIS")

        print(
            oracle_summary[
                (oracle_summary["Scheme"] == scheme)
                & (oracle_summary["Condition"] == condition)
            ][["OracleMethod", "MeanRegret", "MaxRegret"]]
            .sort_values("MeanRegret")
            .to_string(index=False)
        )

print("\nMODEL COMPLEMENTARITY")

print(complementarity.to_string(index=False))

print("\nTotal evaluations:", len(results))

print("New model fits: 0")

print("Total runtime:", time.perf_counter() - start)

print("\nV5.3 HYBRID FEASIBILITY COMPLETE")
