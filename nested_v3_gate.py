import json
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT = Path("results_v3/nested")

PROPOSALS = OUTPUT / "proposal_cache"
MARGINAL = OUTPUT / "marginal_cache"
CACHE = OUTPUT / "gate_cache"

CACHE.mkdir(parents=True, exist_ok=True)

GROUPS = ["Region", "Year", "Scenario"]

PAIR_KEYS = GROUPS + ["TargetA", "TargetB", "InnerFold"]

THRESHOLDS = [
    0.0,
    0.00025,
    0.0005,
    0.001,
    0.002,
    0.003,
    0.005,
    0.0075,
    0.01,
    0.015,
    0.02,
    1e9,
]

EPSILON = 1e-10

with open(OUTPUT / "outer_folds.json") as file:
    folds = json.load(file)


def load_fold(fold_id):

    proposals = pd.read_csv(
        PROPOSALS / fold_id / "inner_proposals.csv", keep_default_na=False
    )

    marginal = pd.read_csv(MARGINAL / fold_id / "inner_marginal_predictions.csv")

    assert not proposals.duplicated(GROUPS).any()

    assert not marginal.duplicated(PAIR_KEYS).any()

    merged = proposals.merge(
        marginal[PAIR_KEYS + ["DeltaUtility", "RF_Prediction", "HGB_Prediction"]],
        on=PAIR_KEYS,
        how="left",
        validate="one_to_one",
    )

    changed = merged["StaticTarget"] != merged["AdaptiveTarget"]

    merged["ProposedChange"] = changed

    assert (
        not merged.loc[changed, ["DeltaUtility", "RF_Prediction", "HGB_Prediction"]]
        .isna()
        .any()
        .any()
    )

    # Unchanged decisions have no distinct
    # pairwise comparison.

    for column in ["DeltaUtility", "RF_Prediction", "HGB_Prediction"]:
        merged[column] = merged[column].fillna(0.0)

    merged["RF_Gain"] = merged["RF_Prediction"] * merged["Direction"]

    merged["HGB_Gain"] = merged["HGB_Prediction"] * merged["Direction"]

    merged["EnsembleGain"] = np.minimum(merged["RF_Gain"], merged["HGB_Gain"])

    actual_directional_gain = merged["DeltaUtility"] * merged["Direction"]

    # Verify that the pairwise outcomes agree
    # with the independently calculated regret.

    assert np.allclose(actual_directional_gain, merged["ActualGain"], atol=1e-9, rtol=0)

    merged["Condition"] = np.where(
        merged["Scenario"] == "historical", "Historical", "Climate Shift"
    )

    return merged


def evaluate_threshold(data, threshold):

    accepted = data["ProposedChange"] & (data["EnsembleGain"] > threshold)

    regret = np.where(accepted, data["AdaptiveRegret"], data["StaticRegret"])

    decisions = data.copy()

    decisions["Accepted"] = accepted

    decisions["GatedRegret"] = regret

    decisions["FinalTarget"] = np.where(
        accepted, data["AdaptiveTarget"], data["StaticTarget"]
    )

    decisions["Threshold"] = threshold

    shifted = decisions[decisions["Condition"] == "Climate Shift"]

    historical = decisions[decisions["Condition"] == "Historical"]

    static_shifted = shifted["StaticRegret"].mean()

    static_historical = historical["StaticRegret"].mean()

    gated_shifted = shifted["GatedRegret"].mean()

    gated_historical = historical["GatedRegret"].mean()

    historical_penalty = max(0.0, gated_historical - static_historical)

    objective = gated_shifted + historical_penalty

    metrics = {
        "Threshold": threshold,
        "Objective": objective,
        "StaticShiftedRegret": static_shifted,
        "AdaptiveShiftedRegret": shifted["AdaptiveRegret"].mean(),
        "GatedShiftedRegret": gated_shifted,
        "StaticHistoricalRegret": static_historical,
        "GatedHistoricalRegret": gated_historical,
        "HistoricalPenalty": historical_penalty,
        "MaxShiftedRegret": shifted["GatedRegret"].max(),
        "AcceptedChanges": int(accepted.sum()),
        "BeneficialAccepted": int((accepted & (data["ActualGain"] > EPSILON)).sum()),
        "HarmfulAccepted": int((accepted & (data["ActualGain"] < -EPSILON)).sum()),
        "NeutralAccepted": int(
            (accepted & (data["ActualGain"].abs() <= EPSILON)).sum()
        ),
        "HistoricalAccepted": int(historical["Accepted"].sum()),
        "ShiftedAccepted": int(shifted["Accepted"].sum()),
    }

    return metrics, decisions


print("\nNESTED V3 GATE CALIBRATION")

all_rankings = []
all_selected = []
all_decisions = []

for fold in folds:
    fold_id = fold["FoldID"]

    folder = CACHE / fold_id

    folder.mkdir(parents=True, exist_ok=True)

    print(f"\nCALIBRATING {fold_id}")

    data = load_fold(fold_id)

    rankings = []

    for threshold in THRESHOLDS:
        metrics, _ = evaluate_threshold(data, threshold)

        rankings.append(metrics)

    ranking = pd.DataFrame(rankings)

    # Conservative tie-breaking:
    # 1. Minimum objective
    # 2. Fewer accepted interventions
    # 3. Higher confidence threshold

    ranking["RoundedObjective"] = ranking["Objective"].round(12)

    ranking = ranking.sort_values(
        ["RoundedObjective", "AcceptedChanges", "Threshold"],
        ascending=[True, True, False],
    ).reset_index(drop=True)

    best = ranking.iloc[0]

    threshold = float(best["Threshold"])

    metrics, decisions = evaluate_threshold(data, threshold)

    static_objective = float(metrics["StaticShiftedRegret"])

    assert metrics["Objective"] <= static_objective + EPSILON

    ranking["FoldID"] = fold_id

    ranking["Scheme"] = fold["Scheme"]

    decisions["FoldID"] = fold_id

    decisions["Scheme"] = fold["Scheme"]

    selected = {
        "FoldID": fold_id,
        "Scheme": fold["Scheme"],
        "Contexts": len(data),
        "ProposedChanges": int(data["ProposedChange"].sum()),
        **metrics,
    }

    selected["ShiftedReductionPercent"] = (
        100.0
        * (metrics["StaticShiftedRegret"] - metrics["GatedShiftedRegret"])
        / metrics["StaticShiftedRegret"]
        if metrics["StaticShiftedRegret"] > 0
        else 0.0
    )

    ranking.to_csv(folder / "threshold_rankings.csv", index=False)

    decisions.to_csv(folder / "calibrated_inner_decisions.csv", index=False)

    with open(folder / "gate_parameters.json", "w") as file:
        json.dump(
            {
                "threshold": threshold,
                "water_weight": 0.5,
                "ensemble_rule": "Minimum directional predicted gain",
                "historical_penalty_weight": 1.0,
                "calibration_contexts": len(data),
                "status": "Inner-fold calibrated",
            },
            file,
            indent=4,
        )

    all_rankings.append(ranking)

    all_selected.append(selected)

    all_decisions.append(decisions)

    print(f"Selected threshold: {threshold}")

    print("Static shifted regret:", round(metrics["StaticShiftedRegret"], 8))

    print("Gated shifted regret:", round(metrics["GatedShiftedRegret"], 8))

    print("Accepted changes:", metrics["AcceptedChanges"])

    print("Beneficial accepted:", metrics["BeneficialAccepted"])

    print("Harmful accepted:", metrics["HarmfulAccepted"])


summary = pd.DataFrame(all_selected)

rankings = pd.concat(all_rankings, ignore_index=True)

decisions = pd.concat(all_decisions, ignore_index=True)

summary.to_csv(OUTPUT / "nested_gate_summary.csv", index=False)

rankings.to_csv(OUTPUT / "nested_gate_rankings.csv", index=False)

decisions.to_csv(OUTPUT / "nested_gate_inner_decisions.csv", index=False)

print("\nSELECTED GATE THRESHOLDS\n")

print(
    summary[
        [
            "FoldID",
            "Threshold",
            "StaticShiftedRegret",
            "AdaptiveShiftedRegret",
            "GatedShiftedRegret",
            "ShiftedReductionPercent",
            "AcceptedChanges",
            "BeneficialAccepted",
            "HarmfulAccepted",
        ]
    ].to_string(index=False)
)

print("\nTHRESHOLD DISTRIBUTION\n")

print(summary["Threshold"].value_counts().sort_index().to_string())

print("\nINNER CALIBRATION PERFORMANCE\n")

performance = decisions.groupby(["Scheme", "Condition"])[
    ["StaticRegret", "AdaptiveRegret", "GatedRegret"]
].mean()

print(performance.to_string())

print("\nTotal accepted interventions:", summary["AcceptedChanges"].sum())

print("Total beneficial accepted:", summary["BeneficialAccepted"].sum())

print("Total harmful accepted:", summary["HarmfulAccepted"].sum())

print("Total neutral accepted:", summary["NeutralAccepted"].sum())

print("Abstain-all outer folds:", (summary["Threshold"] == 1e9).sum())

print("Completed gate calibrations:", len(summary))

assert len(summary) == len(folds)

print("\nNESTED GATE CALIBRATION COMPLETE")
