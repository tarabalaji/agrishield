import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from hybrid_controller_training import (
    CONFIGURATIONS,
    DATASET,
    FOLDS,
    GROUPS,
    PILOT_FOLDS,
    build_pairs,
    generate_controller_data,
)
from train_hybrid_controller import select_adaptive

OUTPUT = Path("results_v5")
CONTROLLER = OUTPUT / "controller"
NESTED = Path("results_v3/nested")

KEYS = ["FoldID"] + GROUPS


def evaluate_fold(fold):

    fold_id = fold["FoldID"]
    fold_dir = CONTROLLER / fold_id

    print(f"\nOUTER FOLD: {fold_id}")

    base = joblib.load(NESTED / "repair_cache" / fold_id / "base_model.joblib")

    repair_bundle = joblib.load(OUTPUT / f"{fold_id}_pairwise_repair.joblib")

    direct_bundle = joblib.load(OUTPUT / f"{fold_id}_direct_climate_only.joblib")

    controller = joblib.load(fold_dir / "controller.joblib")

    climate_reference = joblib.load(fold_dir / "climate_reference.joblib")

    validation = DATASET.loc[fold["ValidationRows"]].copy()

    adaptation = DATASET.loc[fold["AdaptationTrainingRows"]].copy()

    group_column = "Year" if fold["Scheme"] == "temporal" else "Region"

    assert set(validation[group_column]).isdisjoint(adaptation[group_column])

    pairs = build_pairs(validation, base, training=False)

    contexts, decisions, scores = generate_controller_data(
        validation,
        pairs,
        repair_bundle["models"],
        direct_bundle["models"],
        climate_reference["scaler"],
        climate_reference["reference"],
        fold,
        inner_fold=0,
    )

    configurations = controller["configurations"]

    assert set(configurations) == {name for name, _, _ in CONFIGURATIONS}

    features = controller["features"]

    assert not contexts[features].isna().any().any()

    predictions = controller["model"].predict(contexts[features])

    predictions = np.maximum(predictions, 0.0)

    fixed_index = controller["fixed_index"]

    fixed_indices = np.full(len(contexts), fixed_index, dtype=int)

    if controller["adaptive_enabled"]:
        selected, accepted, predicted_gain = select_adaptive(
            predictions, fixed_indices, controller["threshold"]
        )

    else:
        selected = fixed_indices.copy()

        accepted = np.zeros(len(contexts), dtype=bool)

        predicted_gain = np.zeros(len(contexts))

    logs = contexts[KEYS + ["Scheme", "Condition"]].copy()

    logs["SelectedConfiguration"] = [configurations[i] for i in selected]

    logs["FixedConfiguration"] = controller["fixed_configuration"]

    logs["Accepted"] = accepted

    logs["PredictedGain"] = predicted_gain

    logs["Threshold"] = controller["threshold"]

    logs["ControllerModel"] = controller["model_name"]

    logs["FeatureSet"] = controller["feature_set"]

    # Evaluate each candidate using the
    # already generated simulator outcomes.

    results = []

    methods = {
        "Static": "Static",
        "V5.2 Residual Repair": "Repair",
        "Direct Climate Only": "Direct",
        "Fixed Repair25": "Repair25",
        "Fixed Repair50": "Repair50",
        "Fixed Repair75": "Repair75",
        "Inner-Selected Fixed Blend": controller["fixed_configuration"],
    }

    for method, configuration in methods.items():
        subset = decisions[decisions["Configuration"] == configuration].copy()

        subset["Method"] = method

        results.append(subset)

    adaptive = decisions.merge(
        logs[KEYS + ["SelectedConfiguration"]],
        left_on=KEYS + ["Configuration"],
        right_on=KEYS + ["SelectedConfiguration"],
        validate="one_to_one",
    )

    adaptive["Method"] = "V5.3 Adaptive Controller"

    assert len(adaptive) == len(contexts)

    results.append(adaptive)

    # Hindsight oracle: diagnostic only.

    oracle = (
        decisions.sort_values(["Regret", "Configuration"]).drop_duplicates(KEYS).copy()
    )

    oracle["Method"] = "Configuration Oracle"

    results.append(oracle)

    results = pd.concat(results, ignore_index=True)

    fixed = results[results["Method"] == "Inner-Selected Fixed Blend"][
        KEYS + ["Regret", "SelectedTarget"]
    ].rename(columns={"Regret": "FixedRegret", "SelectedTarget": "FixedTarget"})

    observed = adaptive[KEYS + ["Regret", "SelectedTarget"]].rename(
        columns={"Regret": "AdaptiveRegret", "SelectedTarget": "AdaptiveTarget"}
    )

    logs = logs.merge(fixed, on=KEYS, validate="one_to_one").merge(
        observed, on=KEYS, validate="one_to_one"
    )

    logs["ActualGain"] = logs["FixedRegret"] - logs["AdaptiveRegret"]

    logs["Improved"] = logs["ActualGain"] > 1e-10

    logs["Worsened"] = logs["ActualGain"] < -1e-10

    logs["TargetChanged"] = logs["FixedTarget"] != logs["AdaptiveTarget"]

    logs["NeutralOverride"] = logs["Accepted"] & ~logs["Improved"] & ~logs["Worsened"]

    assert len(results) == (len(contexts) * 9)

    assert not results.duplicated(KEYS + ["Method"]).any()

    assert (results["Regret"] >= 0).all()

    print("Validation contexts:", len(contexts))

    print("Fixed configuration:", controller["fixed_configuration"])

    print("Controller:", controller["model_name"])

    print("Accepted:", logs["Accepted"].sum())

    print("Improved:", logs["Improved"].sum())

    print("Worsened:", logs["Worsened"].sum())

    print(results.groupby(["Condition", "Method"])["Regret"].mean().to_string())

    return results, logs, contexts, scores


def main():

    start = time.perf_counter()

    result_frames = []
    log_frames = []
    context_frames = []
    score_frames = []

    print("\nV5.3 OUTER CONTROLLER EVALUATION")

    for fold in FOLDS:
        if fold["FoldID"] not in PILOT_FOLDS:
            continue

        results, logs, contexts, scores = evaluate_fold(fold)

        result_frames.append(results)
        log_frames.append(logs)
        context_frames.append(contexts)
        score_frames.append(scores)

    results = pd.concat(result_frames, ignore_index=True)

    logs = pd.concat(log_frames, ignore_index=True)

    contexts = pd.concat(context_frames, ignore_index=True)

    scores = pd.concat(score_frames, ignore_index=True)

    assert len(contexts) == 972

    assert len(results) == 972 * 9

    # Verify reproduction of earlier
    # residual and direct pilot results.

    reference = pd.read_csv(OUTPUT / "ablation_decisions.csv")

    reproduction_methods = {
        "V5.2 Residual Repair": "Full V5.2",
        "Direct Climate Only": "Direct Climate Only",
    }

    for method, configuration in reproduction_methods.items():
        expected = reference[
            (reference["Configuration"] == configuration)
            & (reference["Strength"] == 1.0)
        ][KEYS + ["Regret"]].rename(columns={"Regret": "ReferenceRegret"})

        observed = results[
            (results["Method"] == method)
            & (results["FoldID"].isin(expected["FoldID"].unique()))
        ]

        check = observed.merge(expected, on=KEYS, validate="one_to_one")

        assert len(check) == len(observed) == len(expected) == 459

        assert np.allclose(
            check["Regret"], check["ReferenceRegret"], atol=1e-10, rtol=0
        ), f"Reproduction failed: {method}"

        print(f"\n{method} reproduction: PASSED")

    # Load previous nested evaluation baselines
    # using exactly the same pilot contexts.

    previous = pd.read_csv(NESTED / "outer_decisions.csv")

    baseline_methods = [
        "Static",
        "Ungated Adaptive BCDR",
        "Standard Full Retraining",
        "Temporal Full Retraining",
        "Direct Utility RF",
        "Direct Utility HGB",
        "Direct Utility Ensemble",
        "Marginal-Only Ensemble",
        "Gated BCDR",
    ]

    baselines = previous[
        previous["FoldID"].isin(PILOT_FOLDS) & previous["Method"].isin(baseline_methods)
    ].copy()

    expected_keys = contexts[KEYS].drop_duplicates()

    for method in baseline_methods:
        subset = baselines[baselines["Method"] == method]

        check = expected_keys.merge(subset[KEYS], on=KEYS, validate="one_to_one")

        assert len(check) == len(expected_keys)

        assert len(subset) == len(expected_keys)

    # Verify the static baseline before
    # removing its duplicate representation.

    static_check = results[results["Method"] == "Static"].merge(
        baselines[baselines["Method"] == "Static"][KEYS + ["Regret"]].rename(
            columns={"Regret": "PreviousRegret"}
        ),
        on=KEYS,
        validate="one_to_one",
    )

    assert len(static_check) == 972

    assert np.allclose(
        static_check["Regret"], static_check["PreviousRegret"], atol=1e-10, rtol=0
    )

    print("\nStatic reproduction: PASSED")

    baselines = baselines[baselines["Method"] != "Static"]

    common_columns = KEYS + [
        "Scheme",
        "Condition",
        "Method",
        "SelectedTarget",
        "SelectedYield",
        "SelectedWater",
        "Regret",
    ]

    combined = pd.concat(
        [results[common_columns], baselines[common_columns]], ignore_index=True
    )

    assert not combined.duplicated(KEYS + ["Method"]).any()

    summary = combined.groupby(["Scheme", "Condition", "Method"], as_index=False).agg(
        Contexts=("Regret", "size"),
        MeanRegret=("Regret", "mean"),
        MaxRegret=("Regret", "max"),
        MeanYield=("SelectedYield", "mean"),
        MeanWater=("SelectedWater", "mean"),
    )

    fold_summary = combined.groupby(
        ["FoldID", "Scheme", "Condition", "Method"], as_index=False
    ).agg(
        Contexts=("Regret", "size"),
        MeanRegret=("Regret", "mean"),
        MaxRegret=("Regret", "max"),
    )

    static_summary = summary[summary["Method"] == "Static"][
        ["Scheme", "Condition", "MeanRegret"]
    ].rename(columns={"MeanRegret": "StaticMeanRegret"})

    summary = summary.merge(
        static_summary, on=["Scheme", "Condition"], validate="many_to_one"
    )

    summary["ReductionVsStaticPercent"] = (
        100
        * (summary["StaticMeanRegret"] - summary["MeanRegret"])
        / summary["StaticMeanRegret"].replace(0, np.nan)
    )

    override_summary = logs.groupby(["Scheme", "Condition"], as_index=False).agg(
        Contexts=("Accepted", "size"),
        Accepted=("Accepted", "sum"),
        Improved=("Improved", "sum"),
        Worsened=("Worsened", "sum"),
        NeutralOverrides=("NeutralOverride", "sum"),
        TargetChanged=("TargetChanged", "sum"),
        MeanActualGain=("ActualGain", "mean"),
        MeanFixedRegret=("FixedRegret", "mean"),
        MeanAdaptiveRegret=("AdaptiveRegret", "mean"),
    )

    configuration_summary = (
        logs.groupby(["Scheme", "Condition", "SelectedConfiguration"], as_index=False)
        .size()
        .rename(columns={"size": "Selections"})
    )

    # Paired comparison against every method.

    adaptive = combined[combined["Method"] == "V5.3 Adaptive Controller"][
        KEYS + ["Regret"]
    ].rename(columns={"Regret": "AdaptiveRegret"})

    paired = combined.merge(adaptive, on=KEYS, validate="many_to_one")

    paired["AdaptiveGain"] = paired["Regret"] - paired["AdaptiveRegret"]

    paired["AdaptiveBetter"] = paired["AdaptiveGain"] > 1e-10

    paired["BaselineBetter"] = paired["AdaptiveGain"] < -1e-10

    paired["Tied"] = paired["AdaptiveGain"].abs() <= 1e-10

    paired_summary = paired.groupby(
        ["Scheme", "Condition", "Method"], as_index=False
    ).agg(
        Contexts=("Regret", "size"),
        AdaptiveBetter=("AdaptiveBetter", "sum"),
        BaselineBetter=("BaselineBetter", "sum"),
        Tied=("Tied", "sum"),
        MeanGain=("AdaptiveGain", "mean"),
    )

    destination = CONTROLLER / "outer_results"

    destination.mkdir(parents=True, exist_ok=True)

    outputs = {
        "outer_decisions.csv": combined,
        "outer_summary.csv": summary,
        "outer_fold_summary.csv": fold_summary,
        "outer_controller_logs.csv": logs,
        "outer_context_features.csv": contexts,
        "outer_candidate_scores.csv": scores,
        "outer_override_summary.csv": override_summary,
        "outer_configuration_summary.csv": configuration_summary,
        "outer_paired_summary.csv": paired_summary,
    }

    for filename, frame in outputs.items():
        frame.to_csv(destination / filename, index=False)

    print("\nFINAL OUTER EVALUATION")

    for scheme in ["temporal", "geographic"]:
        for condition in ["Climate Shift", "Historical"]:
            subset = summary[
                (summary["Scheme"] == scheme) & (summary["Condition"] == condition)
            ]

            print(f"\n{scheme.upper()} — {condition}")

            print(
                subset.sort_values("MeanRegret")[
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

    print("\nADAPTIVE OVERRIDE PERFORMANCE")

    print(override_summary.to_string(index=False))

    print("\nCONFIGURATION SELECTIONS")

    print(configuration_summary.to_string(index=False))

    print("\nPAIRED CLIMATE-SHIFT COMPARISONS")

    print(
        paired_summary[paired_summary["Condition"] == "Climate Shift"]
        .sort_values(["Scheme", "MeanGain"], ascending=[True, False])
        .to_string(index=False)
    )

    print("\nFOLD-LEVEL ADAPTIVE PERFORMANCE")

    print(
        fold_summary[
            fold_summary["Method"].isin(
                [
                    "V5.3 Adaptive Controller",
                    "Inner-Selected Fixed Blend",
                    "V5.2 Residual Repair",
                    "Direct Climate Only",
                ]
            )
            & (fold_summary["Condition"] == "Climate Shift")
        ]
        .sort_values(["FoldID", "MeanRegret"])
        .to_string(index=False)
    )

    metadata = {
        "OuterFolds": len(PILOT_FOLDS),
        "EvaluationContexts": len(contexts),
        "Methods": combined["Method"].nunique(),
        "DecisionEvaluations": len(combined),
        "NewModelFits": 0,
        "RuntimeSeconds": time.perf_counter() - start,
    }

    with open(destination / "evaluation_metadata.json", "w") as file:
        json.dump(metadata, file, indent=2)

    print("\nEVALUATION METADATA")

    print(json.dumps(metadata, indent=2))

    print("\nV5.3 OUTER EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
