import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from adaptive_selector import AdaptiveContextModel
from gated_bcdr import GatedBCDR
from seasonal_models import MODULES

OUTPUT = Path("results_v3/nested")

REPAIR_CACHE = OUTPUT / "repair_cache"
MARGINAL_CACHE = OUTPUT / "marginal_cache"
GATE_CACHE = OUTPUT / "gate_cache"
BASELINE_CACHE = OUTPUT / "baseline_cache"

GROUPS = ["Region", "Year", "Scenario"]

YIELD = "Dry yield (tonne/ha)"
WATER = "Seasonal irrigation (mm)"

TARGETS = [target for config in MODULES.values() for target in config["targets"]]

dataset = pd.read_csv(OUTPUT / "indexed_development_data.csv").set_index(
    "RowID", drop=False
)

with open(OUTPUT / "outer_folds.json") as file:
    folds = json.load(file)

with open("results_v3/marginal_feature_names.json") as file:
    PAIR_FEATURES = json.load(file)


def utility(data):

    return data[YIELD].to_numpy() / 15.0 - 0.5 * data[WATER].to_numpy() / 1000.0


def constrain(target, values):

    if target == "MeanWaterStress":
        return np.clip(values, 0, 1)

    return np.maximum(values, 0)


def predict_modular(bundle, inputs):

    working = inputs.copy()

    for name, config in MODULES.items():
        for target in config["targets"]:
            entry = bundle["modules"][name][target]

            predictions = entry["model"].predict(working[entry["features"]])

            working[target] = constrain(target, predictions)

    return utility(working)


def predict_marginal_only(inputs, rf, hgb):

    scores = np.zeros(len(inputs))

    for _, group in inputs.groupby(GROUPS, sort=False):
        group = group.sort_values("IrrigationTarget")

        targets = group["IrrigationTarget"].to_numpy()

        context = group.iloc[0].to_dict()

        records = []
        pair_indices = []

        for i in range(len(targets)):
            for j in range(i + 1, len(targets)):
                record = context.copy()

                record.update(
                    {
                        "TargetA": targets[i],
                        "TargetB": targets[j],
                        "TargetDifference": targets[j] - targets[i],
                        "TargetMidpoint": (targets[i] + targets[j]) / 2,
                    }
                )

                records.append(record)

                pair_indices.append((i, j))

        pair_data = pd.DataFrame(records)[PAIR_FEATURES]

        predicted = (rf.predict(pair_data) + hgb.predict(pair_data)) / 2

        # Recover relative utility scores
        # from all pairwise differences.

        matrix = np.zeros((len(targets), len(targets)))

        for (i, j), delta in zip(pair_indices, predicted):
            matrix[i, j] = delta
            matrix[j, i] = -delta

        relative_utility = matrix.mean(axis=0)

        scores[group.index.to_numpy()] = relative_utility

    return scores


def evaluate_scores(validation, scores, method, fold):

    assert len(scores) == len(validation)

    assert np.isfinite(scores).all()

    working = validation.copy()

    working["PredictedUtility"] = scores

    working["ActualUtility"] = utility(working)

    records = []

    for keys, group in working.groupby(GROUPS, sort=False):
        optimal = group.loc[group["ActualUtility"].idxmax()]

        selected = group.loc[group["PredictedUtility"].idxmax()]

        records.append(
            {
                "Region": keys[0],
                "Year": keys[1],
                "Scenario": keys[2],
                "FoldID": fold["FoldID"],
                "Scheme": fold["Scheme"],
                "Method": method,
                "Condition": (
                    "Historical" if keys[2] == "historical" else "Climate Shift"
                ),
                "OptimalTarget": optimal["IrrigationTarget"],
                "SelectedTarget": selected["IrrigationTarget"],
                "OptimalYield": optimal[YIELD],
                "SelectedYield": selected[YIELD],
                "OptimalWater": optimal[WATER],
                "SelectedWater": selected[WATER],
                "OptimalUtility": optimal["ActualUtility"],
                "SelectedUtility": selected["ActualUtility"],
                "Regret": max(
                    0.0, optimal["ActualUtility"] - selected["ActualUtility"]
                ),
            }
        )

    return pd.DataFrame(records)


all_decisions = []
all_gate_logs = []
all_selection_logs = []
all_runtimes = []

total_start = time.perf_counter()

print("\nNESTED V3 OUTER EVALUATION")

for number, fold in enumerate(folds, start=1):
    fold_id = fold["FoldID"]

    print(f"\nOUTER FOLD {number}/{len(folds)}: {fold_id}")

    validation = dataset.loc[fold["ValidationRows"]].copy()

    validation = validation.sort_values(GROUPS + ["IrrigationTarget"]).reset_index(
        drop=True
    )

    assert (validation.groupby(GROUPS).size() == 11).all()

    inputs = validation.drop(columns=TARGETS, errors="ignore")

    repair_folder = REPAIR_CACHE / fold_id
    marginal_folder = MARGINAL_CACHE / fold_id
    baseline_folder = BASELINE_CACHE / fold_id

    base = joblib.load(repair_folder / "base_model.joblib")

    repair = joblib.load(repair_folder / "repair_model.joblib")

    selector = joblib.load(repair_folder / "selector.joblib")

    rf = joblib.load(marginal_folder / "marginal_rf.joblib")

    hgb = joblib.load(marginal_folder / "marginal_hgb.joblib")

    with open(GATE_CACHE / fold_id / "gate_parameters.json") as file:
        gate_parameters = json.load(file)

    threshold = gate_parameters["threshold"]

    adaptive = AdaptiveContextModel(repair, selector)

    gated = GatedBCDR(
        base, adaptive, rf, hgb, PAIR_FEATURES, threshold=threshold, water_weight=0.5
    )

    standard = joblib.load(baseline_folder / "standard_full_retraining.joblib")

    temporal = joblib.load(baseline_folder / "temporal_full_retraining.joblib")

    direct = joblib.load(baseline_folder / "direct_utility_models.joblib")

    direct_X = inputs[direct["features"]]

    methods = {
        "Static": lambda: utility(base.predict(inputs)),
        "Ungated Adaptive BCDR": lambda: utility(adaptive.predict(inputs)),
        "Standard Full Retraining": lambda: predict_modular(standard, inputs),
        "Temporal Full Retraining": lambda: predict_modular(temporal, inputs),
        "Direct Utility RF": lambda: direct["models"]["rf"].predict(direct_X),
        "Direct Utility HGB": lambda: direct["models"]["hgb"].predict(direct_X),
        "Direct Utility Ensemble": lambda: (
            (
                direct["models"]["rf"].predict(direct_X)
                + direct["models"]["hgb"].predict(direct_X)
            )
            / 2
        ),
        "Marginal-Only Ensemble": lambda: predict_marginal_only(inputs, rf, hgb),
        "Gated BCDR": lambda: utility(gated.predict(inputs)),
    }

    fold_decisions = []

    for method, predict in methods.items():
        start = time.perf_counter()

        scores = predict()

        runtime = time.perf_counter() - start

        decisions = evaluate_scores(validation, scores, method, fold)

        fold_decisions.append(decisions)

        all_runtimes.append(
            {
                "FoldID": fold_id,
                "Scheme": fold["Scheme"],
                "Method": method,
                "Contexts": len(decisions),
                "InferenceSeconds": runtime,
            }
        )

        if method == "Ungated Adaptive BCDR":
            selection_log = pd.DataFrame(adaptive.selection_log)

            selection_log["FoldID"] = fold_id

            selection_log["Scheme"] = fold["Scheme"]

            all_selection_logs.append(selection_log)

        shifted = decisions[decisions["Condition"] == "Climate Shift"]

        print(f"{method:28s} | Regret: {shifted['Regret'].mean():.8f} | {runtime:.3f}s")

    gate_log = pd.DataFrame(gated.decision_log)

    gate_log["FoldID"] = fold_id

    gate_log["Scheme"] = fold["Scheme"]

    all_gate_logs.append(gate_log)

    fold_results = pd.concat(fold_decisions, ignore_index=True)

    # Verify the gate's logged decisions
    # against the actual evaluated decisions.

    gated_results = fold_results[fold_results["Method"] == "Gated BCDR"]

    checked = gated_results.merge(
        gate_log[GROUPS + ["FinalTarget"]], on=GROUPS, validate="one_to_one"
    )

    assert len(checked) == len(gated_results)

    assert (checked["SelectedTarget"] == checked["FinalTarget"]).all()

    all_decisions.append(fold_results)


decisions = pd.concat(all_decisions, ignore_index=True)

gate_logs = pd.concat(all_gate_logs, ignore_index=True)

selection_logs = pd.concat(all_selection_logs, ignore_index=True)

runtimes = pd.DataFrame(all_runtimes)

assert len(decisions) == 486 * 2 * 9

assert not decisions.duplicated(["Scheme", "Method"] + GROUPS).any()

assert not decisions.isna().any().any()

assert (decisions["Regret"] >= 0).all()

summary = decisions.groupby(["Scheme", "Condition", "Method"], as_index=False).agg(
    Contexts=("Regret", "size"),
    MeanRegret=("Regret", "mean"),
    MaxRegret=("Regret", "max"),
    MedianRegret=("Regret", "median"),
    MeanYield=("SelectedYield", "mean"),
    MeanWater=("SelectedWater", "mean"),
    MeanUtility=("SelectedUtility", "mean"),
)

summary = summary.sort_values(["Scheme", "Condition", "MeanRegret"])

static = summary[summary["Method"] == "Static"][
    ["Scheme", "Condition", "MeanRegret"]
].rename(columns={"MeanRegret": "StaticRegret"})

summary = summary.merge(static, on=["Scheme", "Condition"], validate="many_to_one")

summary["ReductionVsStaticPercent"] = np.where(
    summary["StaticRegret"] > 0,
    100 * (summary["StaticRegret"] - summary["MeanRegret"]) / summary["StaticRegret"],
    np.nan,
)

fold_summary = decisions.groupby(
    ["FoldID", "Scheme", "Condition", "Method"], as_index=False
).agg(
    Contexts=("Regret", "size"),
    MeanRegret=("Regret", "mean"),
    MaxRegret=("Regret", "max"),
    MeanYield=("SelectedYield", "mean"),
    MeanWater=("SelectedWater", "mean"),
)

paired = decisions.pivot(
    index=["Scheme"] + GROUPS, columns="Method", values="Regret"
).reset_index()

paired["Condition"] = np.where(
    paired["Scenario"] == "historical", "Historical", "Climate Shift"
)

for method in [
    "Static",
    "Ungated Adaptive BCDR",
    "Standard Full Retraining",
    "Temporal Full Retraining",
    "Direct Utility RF",
    "Direct Utility HGB",
    "Direct Utility Ensemble",
    "Marginal-Only Ensemble",
]:
    paired[f"Gain_vs_{method}"] = paired[method] - paired["Gated BCDR"]

decisions.to_csv(OUTPUT / "outer_decisions.csv", index=False)

summary.to_csv(OUTPUT / "outer_summary.csv", index=False)

fold_summary.to_csv(OUTPUT / "outer_fold_results.csv", index=False)

paired.to_csv(OUTPUT / "outer_paired_regret.csv", index=False)

gate_logs.to_csv(OUTPUT / "outer_gate_logs.csv", index=False)

selection_logs.to_csv(OUTPUT / "outer_selection_logs.csv", index=False)

runtimes.to_csv(OUTPUT / "outer_inference_runtime.csv", index=False)

print("\nFINAL OUTER EVALUATION RESULTS")

for scheme in ["temporal", "geographic"]:
    for condition in ["Climate Shift", "Historical"]:
        print(f"\n{scheme.upper()} — {condition}")

        subset = summary[
            (summary["Scheme"] == scheme) & (summary["Condition"] == condition)
        ]

        print(
            subset[
                [
                    "Method",
                    "Contexts",
                    "MeanRegret",
                    "MaxRegret",
                    "MeanYield",
                    "MeanWater",
                    "ReductionVsStaticPercent",
                ]
            ].to_string(index=False)
        )

print("\nGATED BCDR PAIRED COMPARISONS")

for scheme in ["temporal", "geographic"]:
    subset = paired[
        (paired["Scheme"] == scheme) & (paired["Condition"] == "Climate Shift")
    ]

    print(f"\n{scheme.upper()}")

    for column in paired.columns:
        if not column.startswith("Gain_vs_"):
            continue

        gains = subset[column]

        print(
            column,
            "| Improved:",
            (gains > 1e-10).sum(),
            "| Worsened:",
            (gains < -1e-10).sum(),
            "| Tied:",
            (gains.abs() <= 1e-10).sum(),
        )

print("\nGATE ACCEPTANCE SUMMARY")

gate_logs["ProposedChange"] = gate_logs["StaticTarget"] != gate_logs["AdaptiveTarget"]

print(gate_logs.groupby("Scheme"
)[["ProposedChange", "Accepted"]].sum().to_string())

print("\nTotal decisions:", len(decisions))

print("Total gate evaluations:", len(gate_logs))

print("Total runtime:", time.perf_counter() - total_start)

print("\nNESTED V3 OUTER EVALUATION COMPLETE")
