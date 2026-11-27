import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

OUTPUT = Path("results_v3/nested")
V4_OUTPUT = Path("results_v4")

V4_OUTPUT.mkdir(exist_ok=True)

GROUPS = ["Region", "Year", "Scenario"]

YIELD = "Dry yield (tonne/ha)"
WATER = "Seasonal irrigation (mm)"

dataset = pd.read_csv(OUTPUT / "indexed_development_data.csv").set_index(
    "RowID", drop=False
)

decisions = pd.read_csv(OUTPUT / "outer_decisions.csv")

with open(OUTPUT / "outer_folds.json") as file:
    folds = json.load(file)

with open("results_v3/marginal_feature_names.json") as file:
    PAIR_FEATURES = json.load(file)

CANDIDATE_METHODS = [
    "Static",
    "Ungated Adaptive BCDR",
    "Marginal-Only Ensemble",
    "Direct Utility HGB",
    "Direct Utility Ensemble",
]

THRESHOLDS = [0.0, 0.00025, 0.0005, 0.001, 0.002, 0.003, 0.005]

STRATEGIES = [
    "Marginal Mean",
    "Conservative Marginal",
    "Three Model Mean",
    "Three Model Median",
    "Conservative Consensus",
]


def utility(data):

    return data[YIELD].to_numpy() / 15.0 - 0.5 * data[WATER].to_numpy() / 1000.0


def construct_pair(context, a, b):

    record = context.copy()

    record.update(
        {
            "TargetA": min(a, b),
            "TargetB": max(a, b),
            "TargetDifference": abs(b - a),
            "TargetMidpoint": (a + b) / 2,
        }
    )

    return record


def build_evidence(group, candidates, rf, hgb, direct):

    group = group.sort_values("IrrigationTarget")

    context = group.iloc[0].to_dict()

    direct_X = group[direct["features"]]

    direct_predictions = (
        direct["models"]["rf"].predict(direct_X)
        + direct["models"]["hgb"].predict(direct_X)
    ) / 2

    direct_scores = dict(zip(group["IrrigationTarget"], direct_predictions))

    records = []
    pairs = []

    for i, a in enumerate(candidates):
        for b in candidates[i + 1 :]:
            records.append(construct_pair(context, a, b))

            pairs.append((a, b))

    evidence = {}

    if not records:
        return evidence

    X = pd.DataFrame(records)[PAIR_FEATURES]

    rf_predictions = rf.predict(X)

    hgb_predictions = hgb.predict(X)

    for (a, b), r, h in zip(pairs, rf_predictions, hgb_predictions):
        d = direct_scores[b] - direct_scores[a]

        evidence[(a, b)] = np.array([r, h, d])

        evidence[(b, a)] = -evidence[(a, b)]

    return evidence


def estimate_gain(values, strategy):

    r, h, d = values

    if strategy == "Marginal Mean":
        return (r + h) / 2

    if strategy == "Conservative Marginal":
        return min(r, h)

    if strategy == "Three Model Mean":
        return np.mean(values)

    if strategy == "Three Model Median":
        return np.median(values)

    if strategy == "Conservative Consensus":
        return np.min(values)

    raise ValueError(strategy)


def arbitrate(candidates, anchor, evidence, strategy, threshold):

    selected = anchor

    best_gain = threshold

    for candidate in candidates:
        if candidate == anchor:
            continue

        gain = estimate_gain(evidence[(anchor, candidate)], strategy)

        if gain > best_gain:
            selected = candidate

            best_gain = gain

    return selected


all_records = []

start = time.perf_counter()

print("\nAGRISHIELD V4 PROTOTYPE")

for number, fold in enumerate(folds, start=1):
    fold_id = fold["FoldID"]

    print(f"\nFOLD {number}/{len(folds)}: {fold_id}")

    validation = dataset.loc[fold["ValidationRows"]].copy()

    fold_decisions = decisions[decisions["FoldID"] == fold_id]

    proposals = fold_decisions.pivot(
        index=GROUPS, columns="Method", values="SelectedTarget"
    )

    marginal_folder = OUTPUT / "marginal_cache" / fold_id

    baseline_folder = OUTPUT / "baseline_cache" / fold_id

    rf = joblib.load(marginal_folder / "marginal_rf.joblib")

    hgb = joblib.load(marginal_folder / "marginal_hgb.joblib")

    direct = joblib.load(baseline_folder / "direct_utility_models.joblib")

    for keys, group in validation.groupby(GROUPS):
        group = group.sort_values("IrrigationTarget").copy()

        assert len(group) == 11

        proposed = proposals.loc[keys]

        candidates = sorted(set(proposed[method] for method in CANDIDATE_METHODS))

        anchor = proposed["Direct Utility Ensemble"]

        # Predictions are constructed without
        # access to simulated outcome columns.

        inputs = group.drop(
            columns=["MeanSoilWater", "TotalActualET", "MeanWaterStress", YIELD, WATER]
        )

        evidence = build_evidence(inputs, candidates, rf, hgb, direct)

        # Actual utility is used only for evaluation.

        group["ActualUtility"] = utility(group)

        outcomes = group.set_index("IrrigationTarget")

        optimal_utility = group["ActualUtility"].max()

        anchor_utility = outcomes.loc[anchor, "ActualUtility"]

        for strategy in STRATEGIES:
            for threshold in THRESHOLDS:
                selected = arbitrate(candidates, anchor, evidence, strategy, threshold)

                selected_outcome = outcomes.loc[selected]

                selected_utility = selected_outcome["ActualUtility"]

                sources = [
                    method
                    for method in CANDIDATE_METHODS
                    if proposed[method] == selected
                ]

                repair_exclusive = sources == ["Ungated Adaptive BCDR"]

                all_records.append(
                    {
                        "FoldID": fold_id,
                        "Scheme": fold["Scheme"],
                        "Region": keys[0],
                        "Year": keys[1],
                        "Scenario": keys[2],
                        "Condition": (
                            "Historical" if keys[2] == "historical" else "Climate Shift"
                        ),
                        "Strategy": strategy,
                        "Threshold": threshold,
                        "CandidateCount": len(candidates),
                        "AnchorTarget": anchor,
                        "SelectedTarget": selected,
                        "SelectedSources": "|".join(sources),
                        "RepairExclusive": repair_exclusive,
                        "ChangedDecision": selected != anchor,
                        "SelectedYield": selected_outcome[YIELD],
                        "SelectedWater": selected_outcome[WATER],
                        "SelectedUtility": selected_utility,
                        "AnchorRegret": (optimal_utility - anchor_utility),
                        "Regret": (optimal_utility - selected_utility),
                        "Gain": (selected_utility - anchor_utility),
                    }
                )

    print("Completed:", fold_id)


results = pd.DataFrame(all_records)

assert len(results) == (972 * len(STRATEGIES) * len(THRESHOLDS))

assert not results.isna().any().any()

assert (results["Regret"] >= -1e-10).all()

results["Improved"] = results["Gain"] > 1e-10

results["Worsened"] = results["Gain"] < -1e-10

results["RepairExclusiveImprovement"] = results["RepairExclusive"] & results["Improved"]

summary = results.groupby(
    ["Scheme", "Condition", "Strategy", "Threshold"], as_index=False
).agg(
    Contexts=("Regret", "size"),
    MeanRegret=("Regret", "mean"),
    MaxRegret=("Regret", "max"),
    AnchorRegret=("AnchorRegret", "mean"),
    MeanYield=("SelectedYield", "mean"),
    MeanWater=("SelectedWater", "mean"),
    MeanCandidates=("CandidateCount", "mean"),
    Changes=("ChangedDecision", "sum"),
    Improved=("Improved", "sum"),
    Worsened=("Worsened", "sum"),
    RepairExclusive=("RepairExclusive", "sum"),
    RepairExclusiveImprovements=("RepairExclusiveImprovement", "sum"),
)

summary["ReductionVsDirectPercent"] = (
    100
    * (summary["AnchorRegret"] - summary["MeanRegret"])
    / summary["AnchorRegret"].clip(lower=1e-12)
)

summary = summary.sort_values(["Scheme", "Condition", "MeanRegret"])

results.to_csv(V4_OUTPUT / "prototype_decisions.csv", index=False)

summary.to_csv(V4_OUTPUT / "prototype_summary.csv", index=False)

print("\nV4 PROTOTYPE RESULTS")

for scheme in ["temporal", "geographic"]:
    for condition in ["Climate Shift", "Historical"]:
        subset = summary[
            (summary["Scheme"] == scheme) & (summary["Condition"] == condition)
        ]

        print(f"\n{scheme.upper()} — {condition}")

        print(
            subset[
                [
                    "Strategy",
                    "Threshold",
                    "MeanRegret",
                    "MaxRegret",
                    "ReductionVsDirectPercent",
                    "Changes",
                    "Improved",
                    "Worsened",
                    "RepairExclusive",
                    "RepairExclusiveImprovements",
                ]
            ]
            .head(10)
            .to_string(index=False)
        )

print("\nTotal arbitration configurations:")

print(len(STRATEGIES) * len(THRESHOLDS))

print("\nTotal decision evaluations:", len(results))

print("\nRuntime:", time.perf_counter() - start)

print("\nV4 PROTOTYPE COMPLETE")
