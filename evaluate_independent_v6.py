import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from agrishield_v6 import AgriShieldV6
from hybrid_controller_training import pairwise_scores
from seasonal_models import MODULES

ROOT = Path("frozen_agrishield_v6")
BASELINES = Path("frozen_v6_baselines")

TEST_DIR = Path("independent_test_v6")
OUTPUT = TEST_DIR / "results"

OUTPUT.mkdir(parents=True, exist_ok=True)

GROUPS = ["Region", "Year", "Scenario"]

YIELD = "Dry yield (tonne/ha)"
WATER = "Seasonal irrigation (mm)"

OUTCOME_COLUMNS = ["MeanSoilWater", "TotalActualET", "MeanWaterStress", YIELD, WATER]

TARGETS = list(range(0, 101, 10))

CANDIDATE = "AgriShield V6"

METHODS = [
    CANDIDATE,
    "Static",
    "Standard Full Retraining",
    "Temporal Full Retraining",
    "Direct Utility HGB",
    "Direct Utility Ensemble",
    "Direct Climate Only",
    "Marginal-Only Ensemble",
    "V5.2 Residual Repair",
    "Fixed Repair25",
    "Fixed Repair75",
]

KEYS = GROUPS + ["IrrigationTarget"]


def sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)

    return digest.hexdigest()


def verify_manifest(directory):

    with open(directory / "manifest.json") as file:
        manifest = json.load(file)

    for filename, metadata in manifest["Artifacts"].items():
        path = directory / filename

        assert path.exists(), path

        assert sha256(path) == metadata["SHA256"], f"Frozen artifact changed: {path}"

    print(f"{directory.name}: {len(manifest['Artifacts'])} artifacts verified")

    return manifest


def verify_live_sources():

    filenames = [
        "agrishield_v6.py",
        "hybrid_controller_training.py",
        "seasonal_models.py",
    ]

    for filename in filenames:
        live = Path(filename)

        frozen = ROOT / "source" / filename

        assert live.exists()

        assert frozen.exists()

        assert sha256(live) == sha256(frozen), (
            f"Live source differs from frozen source: {filename}"
        )

    print("Inference source integrity: PASSED")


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


def predict_marginal_only(inputs, bundle):

    features = bundle["features"]

    models = bundle["models"]

    rf = models["RF"] if "RF" in models else models["rf"]

    hgb = models["HGB"] if "HGB" in models else models["hgb"]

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
                        "TargetDifference": (targets[j] - targets[i]),
                        "TargetMidpoint": (targets[i] + targets[j]) / 2,
                    }
                )

                records.append(record)

                pair_indices.append((i, j))

        pair_data = pd.DataFrame(records)[features]

        predicted = (rf.predict(pair_data) + hgb.predict(pair_data)) / 2

        matrix = np.zeros((len(targets), len(targets)))

        for (i, j), delta in zip(pair_indices, predicted):
            matrix[i, j] = delta

            matrix[j, i] = -delta

        relative_utility = matrix.mean(axis=0)

        scores[group.index.to_numpy()] = relative_utility

    return scores


def verify_inputs(inputs, protocol):

    assert len(inputs) == 2376

    assert not inputs.isna().any().any()

    assert not (set(OUTCOME_COLUMNS) & set(inputs.columns))

    assert not inputs.duplicated(KEYS).any()

    assert inputs["SimulationID"].is_unique

    assert set(inputs["Region"]) == set(protocol["IndependentLocations"])

    assert set(inputs["Year"]) == set(protocol["Years"])

    assert set(inputs["Scenario"]) == set(protocol["Scenarios"])

    for _, group in inputs.groupby(GROUPS):
        assert sorted(group["IrrigationTarget"].tolist()) == TARGETS

    assert inputs.groupby(GROUPS).ngroups == 216

    assert inputs.groupby(["Region", "Year"]).ngroups == 24

    numeric = inputs.select_dtypes(include=[np.number])

    assert np.isfinite(numeric.to_numpy()).all()

    print("Outcome-free inference inputs: VERIFIED")


def score_array_to_frame(inputs, scores, method):

    scores = np.asarray(scores, dtype=float)

    assert scores.shape == (len(inputs),)

    assert np.isfinite(scores).all()

    frame = inputs[KEYS].copy()

    frame["Method"] = method

    frame["PredictedScore"] = scores

    return frame


def build_pairwise_candidate_scores(model, inputs):

    pairs = model.predict_pairs(inputs)

    records = []

    for context, group in pairs.groupby(GROUPS):
        assert len(group) == 55

        static = pairwise_scores(group, "BaseDeltaUtility")

        repair = pairwise_scores(group, "RepairedDeltaUtility")

        direct = pairwise_scores(group, "DirectDeltaUtility")

        hybrid = pairwise_scores(group, "HybridDeltaUtility")

        assert np.allclose(hybrid, 0.5 * repair + 0.5 * direct)

        configurations = {
            CANDIDATE: hybrid,
            "Direct Climate Only": direct,
            "V5.2 Residual Repair": repair,
            "Fixed Repair25": (0.25 * repair + 0.75 * direct),
            "Fixed Repair75": (0.75 * repair + 0.25 * direct),
        }

        metadata = dict(zip(GROUPS, context))

        for method, scores in configurations.items():
            assert len(scores) == 11

            assert np.isfinite(scores).all()

            for i, target in enumerate(TARGETS):
                records.append(
                    {
                        **metadata,
                        "IrrigationTarget": target,
                        "Method": method,
                        "PredictedScore": float(scores[i]),
                    }
                )

    return pd.DataFrame(records)


def select_recommendations(candidate_scores):

    records = []

    ordered = candidate_scores.sort_values(["Method"] + KEYS).reset_index(drop=True)

    for keys, group in ordered.groupby(["Method"] + GROUPS, sort=False):
        assert len(group) == 11

        assert sorted(group["IrrigationTarget"].tolist()) == TARGETS

        selected = group.loc[group["PredictedScore"].idxmax()]

        scores = np.sort(group["PredictedScore"].to_numpy())

        records.append(
            {
                "Method": keys[0],
                "Region": keys[1],
                "Year": keys[2],
                "Scenario": keys[3],
                "SelectedTarget": int(selected["IrrigationTarget"]),
                "SelectedPredictedScore": float(selected["PredictedScore"]),
                "DecisionMargin": float(scores[-1] - scores[-2]),
            }
        )

    recommendations = pd.DataFrame(records)

    assert len(recommendations) == 2376

    assert not recommendations.duplicated(["Method"] + GROUPS).any()

    assert (recommendations.groupby("Method").size() == 216).all()

    return recommendations


def run_blind_inference(inputs):

    print("\nPHASE 1: BLIND INFERENCE")

    model = AgriShieldV6(ROOT)

    standard = joblib.load(BASELINES / "standard_full_retraining.joblib")

    temporal = joblib.load(BASELINES / "temporal_full_retraining.joblib")

    direct = joblib.load(BASELINES / "direct_utility_models.joblib")

    marginal = joblib.load(BASELINES / "marginal_only_models.joblib")

    frames = []

    runtimes = []

    def run_method(name, prediction_function):

        start = time.perf_counter()

        scores = prediction_function()

        elapsed = time.perf_counter() - start

        frames.append(score_array_to_frame(inputs, scores, name))

        runtimes.append({"Method": name, "Contexts": 216, "InferenceSeconds": elapsed})

        print(f"{name:30s} | 216 contexts | {elapsed:.3f}s")

    run_method("Static", lambda: utility(model.base.predict(inputs)))

    run_method("Standard Full Retraining", lambda: predict_modular(standard, inputs))

    run_method("Temporal Full Retraining", lambda: predict_modular(temporal, inputs))

    direct_X = inputs[direct["features"]]

    run_method("Direct Utility HGB", lambda: direct["models"]["hgb"].predict(direct_X))

    run_method(
        "Direct Utility Ensemble",
        lambda: (
            (
                direct["models"]["rf"].predict(direct_X)
                + direct["models"]["hgb"].predict(direct_X)
            )
            / 2
        ),
    )

    run_method(
        "Marginal-Only Ensemble", lambda: predict_marginal_only(inputs, marginal)
    )

    start = time.perf_counter()

    pairwise_frame = build_pairwise_candidate_scores(model, inputs)

    elapsed = time.perf_counter() - start

    frames.append(pairwise_frame)

    runtimes.append(
        {
            "Method": "Shared V6 Pairwise Inference",
            "Contexts": 216,
            "InferenceSeconds": elapsed,
        }
    )

    print(f"{'Shared V6 Pairwise Inference':30s} | 216 contexts | {elapsed:.3f}s")

    candidate_scores = pd.concat(frames, ignore_index=True)

    assert len(candidate_scores) == (2376 * len(METHODS))

    assert set(candidate_scores["Method"]) == set(METHODS)

    assert not candidate_scores.duplicated(["Method"] + KEYS).any()

    assert not candidate_scores.isna().any().any()

    recommendations = select_recommendations(candidate_scores)

    # Independently verify recommendations against
    # the original frozen V6 inference interface.

    original_recommendations, original_scores = model.predict(inputs)

    candidate_recommendations = recommendations[recommendations["Method"] == CANDIDATE]

    checked = candidate_recommendations.merge(
        original_recommendations[GROUPS + ["RecommendedTarget"]],
        on=GROUPS,
        validate="one_to_one",
    )

    assert len(checked) == 216

    assert (checked["SelectedTarget"] == checked["RecommendedTarget"]).all()

    checked_scores = candidate_scores[candidate_scores["Method"] == CANDIDATE].merge(
        original_scores[KEYS + ["HybridScore"]], on=KEYS, validate="one_to_one"
    )

    assert len(checked_scores) == 2376

    assert np.allclose(checked_scores["PredictedScore"], checked_scores["HybridScore"])

    print("Frozen V6 recommendation equivalence: PASSED")

    recommendations.to_csv(OUTPUT / "blind_recommendations.csv", index=False)

    candidate_scores.to_csv(OUTPUT / "blind_candidate_scores.csv", index=False)

    original_recommendations.to_csv(
        OUTPUT / "v6_recommendation_details.csv", index=False
    )

    pd.DataFrame(runtimes).to_csv(OUTPUT / "inference_runtimes.csv", index=False)

    print("\nBLIND INFERENCE COMPLETE")

    print("Methods:", len(METHODS))

    print("Recommendations:", len(recommendations))

    print("Candidate scores:", len(candidate_scores))

    print("Observed agricultural outcomes loaded: NO")

    return recommendations


def score_recommendations(recommendations, outcomes):

    print("\nPHASE 2: OUTCOME SCORING")

    assert len(outcomes) == 2376

    assert not outcomes.duplicated(KEYS).any()

    assert not outcomes.isna().any().any()

    outcomes = outcomes.sort_values(KEYS).reset_index(drop=True)

    outcomes["ActualUtility"] = utility(outcomes)

    optimal_indices = outcomes.groupby(GROUPS)["ActualUtility"].idxmax()

    optimal = outcomes.loc[optimal_indices].copy()

    optimal = optimal.rename(
        columns={
            "IrrigationTarget": "OptimalTarget",
            YIELD: "OptimalYield",
            WATER: "OptimalWater",
            "ActualUtility": "OptimalUtility",
        }
    )

    optimal = optimal[
        GROUPS + ["OptimalTarget", "OptimalYield", "OptimalWater", "OptimalUtility"]
    ]

    selected_outcomes = outcomes[KEYS + [YIELD, WATER, "ActualUtility"]].rename(
        columns={
            "IrrigationTarget": "SelectedTarget",
            YIELD: "SelectedYield",
            WATER: "SelectedWater",
            "ActualUtility": "SelectedUtility",
        }
    )

    decisions = recommendations.merge(
        selected_outcomes,
        on=GROUPS + ["SelectedTarget"],
        how="left",
        validate="many_to_one",
    )

    decisions = decisions.merge(optimal, on=GROUPS, how="left", validate="many_to_one")

    assert len(decisions) == 2376

    assert not decisions.isna().any().any()

    raw_regret = decisions["OptimalUtility"] - decisions["SelectedUtility"]

    assert (raw_regret >= -1e-10).all()

    decisions["Regret"] = np.maximum(raw_regret, 0)

    decisions["Condition"] = np.where(
        decisions["Scenario"] == "historical", "Historical", "Climate Shift"
    )

    decisions["LocationYear"] = (
        decisions["Region"] + "_" + decisions["Year"].astype(str)
    )

    decisions["OptimalDecision"] = decisions["Regret"] <= 1e-10

    decisions["ExactTargetMatch"] = (
        decisions["SelectedTarget"] == decisions["OptimalTarget"]
    )

    assert not decisions.duplicated(["Method"] + GROUPS).any()

    counts = decisions.groupby(["Method", "Condition"]).size()

    for method in METHODS:
        assert counts[(method, "Climate Shift")] == 192

        assert counts[(method, "Historical")] == 24

    print("Outcome scoring: PASSED")

    return decisions


def summarize(decisions, grouping):

    return decisions.groupby(grouping, as_index=False).agg(
        Contexts=("Regret", "size"),
        MeanRegret=("Regret", "mean"),
        MedianRegret=("Regret", "median"),
        MaxRegret=("Regret", "max"),
        P95Regret=("Regret", lambda values: values.quantile(0.95)),
        MeanYield=("SelectedYield", "mean"),
        MeanWater=("SelectedWater", "mean"),
        MeanUtility=("SelectedUtility", "mean"),
        OptimalDecisionRate=("OptimalDecision", "mean"),
        ExactTargetMatchRate=("ExactTargetMatch", "mean"),
    )


def add_static_comparison(summary, grouping):

    static = summary[summary["Method"] == "Static"][grouping + ["MeanRegret"]].rename(
        columns={"MeanRegret": "StaticRegret"}
    )

    summary = summary.merge(static, on=grouping, validate="many_to_one")

    summary["ReductionVsStaticPercent"] = (
        100
        * (summary["StaticRegret"] - summary["MeanRegret"])
        / summary["StaticRegret"].replace(0, np.nan)
    )

    return summary


def build_paired_comparisons(decisions):

    paired = decisions.pivot(
        index=GROUPS, columns="Method", values="Regret"
    ).reset_index()

    paired.columns.name = None

    assert len(paired) == 216

    assert not paired.isna().any().any()

    paired["Condition"] = np.where(
        paired["Scenario"] == "historical", "Historical", "Climate Shift"
    )

    paired["LocationYear"] = paired["Region"] + "_" + paired["Year"].astype(str)

    records = []

    for method in METHODS:
        if method == CANDIDATE:
            continue

        column = f"Gain_vs_{method}"

        paired[column] = paired[method] - paired[CANDIDATE]

        for condition in ["Climate Shift", "Historical"]:
            subset = paired[paired["Condition"] == condition]

            gains = subset[column]

            baseline_mean = subset[method].mean()

            candidate_mean = subset[CANDIDATE].mean()

            records.append(
                {
                    "Condition": condition,
                    "Baseline": method,
                    "Candidate": CANDIDATE,
                    "Contexts": len(subset),
                    "BaselineMeanRegret": baseline_mean,
                    "CandidateMeanRegret": candidate_mean,
                    "MeanRegretImprovement": gains.mean(),
                    "RegretReductionPercent": (
                        100 * (baseline_mean - candidate_mean) / baseline_mean
                        if baseline_mean > 0
                        else np.nan
                    ),
                    "Improved": int((gains > 1e-10).sum()),
                    "Worsened": int((gains < -1e-10).sum()),
                    "Tied": int((gains.abs() <= 1e-10).sum()),
                }
            )

    comparisons = pd.DataFrame(records)

    assert len(comparisons) == 20

    assert (
        comparisons["Improved"] + comparisons["Worsened"] + comparisons["Tied"]
        == comparisons["Contexts"]
    ).all()

    return paired, comparisons


def agricultural_tradeoffs(decisions):

    records = []

    for condition in ["Climate Shift", "Historical"]:
        subset = decisions[decisions["Condition"] == condition]

        candidate = subset[subset["Method"] == CANDIDATE]

        for method in METHODS:
            if method == CANDIDATE:
                continue

            baseline = subset[subset["Method"] == method]

            baseline_yield = baseline["SelectedYield"].mean()

            candidate_yield = candidate["SelectedYield"].mean()

            baseline_water = baseline["SelectedWater"].mean()

            candidate_water = candidate["SelectedWater"].mean()

            water_saved = baseline_water - candidate_water

            records.append(
                {
                    "Condition": condition,
                    "Baseline": method,
                    "Candidate": CANDIDATE,
                    "BaselineMeanYield": baseline_yield,
                    "CandidateMeanYield": candidate_yield,
                    "YieldChangeTonnesPerHa": (candidate_yield - baseline_yield),
                    "YieldChangePercent": (
                        100 * (candidate_yield - baseline_yield) / baseline_yield
                        if baseline_yield > 0
                        else np.nan
                    ),
                    "BaselineMeanWaterMM": baseline_water,
                    "CandidateMeanWaterMM": candidate_water,
                    "WaterSavedMM": water_saved,
                    "WaterSavedM3PerHa": (water_saved * 10),
                    "WaterSavingsPercent": (
                        100 * water_saved / baseline_water
                        if baseline_water > 0
                        else np.nan
                    ),
                }
            )

    return pd.DataFrame(records)


def main():

    total_start = time.perf_counter()

    print("\nAGRISHIELD V6 FINAL INDEPENDENT EVALUATION")

    verify_manifest(ROOT)

    baseline_manifest = verify_manifest(BASELINES)

    assert baseline_manifest["V6ManifestSHA256"] == (sha256(ROOT / "manifest.json"))

    verify_live_sources()

    with open(ROOT / "independent_protocol.json") as file:
        protocol = json.load(file)

    with open(TEST_DIR / "simulation_metadata.json") as file:
        simulation_metadata = json.load(file)

    assert simulation_metadata["ModelsRetrained"] is False

    assert simulation_metadata["DatasetRows"] == 2376

    assert simulation_metadata["DecisionContexts"] == 216

    assert simulation_metadata["V6ManifestSHA256"] == (sha256(ROOT / "manifest.json"))

    assert simulation_metadata["BaselineManifestSHA256"] == (
        sha256(BASELINES / "manifest.json")
    )

    input_path = TEST_DIR / "independent_inputs.csv"

    outcome_path = TEST_DIR / "independent_outcomes.csv"

    assert sha256(input_path) == (simulation_metadata["InferenceInputsSHA256"])

    inputs = pd.read_csv(input_path)

    inputs = inputs.sort_values(KEYS).reset_index(drop=True)

    verify_inputs(inputs, protocol)

    print("\nEVALUATION PROTOCOL")

    print("Methods:", len(METHODS))

    print("Locations:", inputs["Region"].nunique())

    print("Contexts:", inputs.groupby(GROUPS).ngroups)

    print("Expected decision evaluations:", 216 * 11)

    print("Primary comparison: AgriShield V6 vs Static")

    print("Primary condition: Climate Shift")

    print("Primary metric: Mean decision regret")

    # PHASE 1: Outcomes are not loaded here.

    recommendations = run_blind_inference(inputs)

    recommendations_path = OUTPUT / "blind_recommendations.csv"

    recommendation_hash = sha256(recommendations_path)

    inference_metadata = {
        "Version": "V6",
        "Methods": METHODS,
        "Recommendations": len(recommendations),
        "CandidateScores": 2376 * len(METHODS),
        "RecommendationsSHA256": recommendation_hash,
        "CandidateScoresSHA256": sha256(OUTPUT / "blind_candidate_scores.csv"),
        "InferenceInputsSHA256": sha256(input_path),
        "V6ManifestSHA256": sha256(ROOT / "manifest.json"),
        "BaselineManifestSHA256": sha256(BASELINES / "manifest.json"),
        "OutcomesLoadedDuringInference": False,
        "ModelsRetrained": False,
        "TimestampUTC": (datetime.now(UTC).isoformat()),
    }

    with open(OUTPUT / "blind_inference_metadata.json", "w") as file:
        json.dump(inference_metadata, file, indent=2)

    print("\nBLIND RECOMMENDATIONS COMMITTED")

    print("SHA256:", recommendation_hash)

    # PHASE 2: Only now load observed outcomes.

    assert sha256(outcome_path) == (simulation_metadata["OutcomesSHA256"])

    outcomes = pd.read_csv(outcome_path)

    input_keys = (
        inputs[["SimulationID"] + KEYS].sort_values(KEYS).reset_index(drop=True)
    )

    outcome_keys = (
        outcomes[["SimulationID"] + KEYS].sort_values(KEYS).reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(input_keys, outcome_keys)

    assert sha256(recommendations_path) == (recommendation_hash)

    recommendations = pd.read_csv(recommendations_path)

    decisions = score_recommendations(recommendations, outcomes)

    region_mapping = {
        location: specification["region"]
        for location, specification in protocol["IndependentLocations"].items()
    }

    decisions["AgriculturalRegion"] = decisions["Region"].map(region_mapping)

    assert not decisions.isna().any().any()

    summary = summarize(decisions, ["Condition", "Method"])

    summary = add_static_comparison(summary, ["Condition"])

    summary = summary.sort_values(["Condition", "MeanRegret", "Method"])

    summary["Rank"] = (
        summary.groupby("Condition")["MeanRegret"].rank(method="min").astype(int)
    )

    scenario_summary = summarize(decisions, ["Scenario", "Method"])

    location_summary = summarize(decisions, ["Region", "Condition", "Method"])

    region_summary = summarize(decisions, ["AgriculturalRegion", "Condition", "Method"])

    year_summary = summarize(decisions, ["Year", "Condition", "Method"])

    paired, comparisons = build_paired_comparisons(decisions)

    tradeoffs = agricultural_tradeoffs(decisions)

    outputs = {
        "independent_decisions.csv": decisions,
        "independent_summary.csv": summary,
        "independent_scenarios.csv": scenario_summary,
        "independent_locations.csv": location_summary,
        "independent_regions.csv": region_summary,
        "independent_years.csv": year_summary,
        "paired_regret.csv": paired,
        "paired_comparisons.csv": comparisons,
        "agricultural_tradeoffs.csv": tradeoffs,
    }

    for filename, frame in outputs.items():
        frame.to_csv(OUTPUT / filename, index=False)

    print("\nFINAL INDEPENDENT EVALUATION RESULTS")

    display_columns = [
        "Rank",
        "Method",
        "Contexts",
        "MeanRegret",
        "MaxRegret",
        "MeanYield",
        "MeanWater",
        "ReductionVsStaticPercent",
    ]

    for condition in ["Climate Shift", "Historical"]:
        print(f"\n{condition.upper()}\n")

        subset = summary[summary["Condition"] == condition]

        print(
            subset[display_columns].to_string(
                index=False, float_format=lambda value: f"{value:.8f}"
            )
        )

    print("\nV6 PAIRED COMPARISONS: CLIMATE SHIFT\n")

    shifted_comparisons = comparisons[comparisons["Condition"] == "Climate Shift"]

    print(
        shifted_comparisons[
            [
                "Baseline",
                "MeanRegretImprovement",
                "RegretReductionPercent",
                "Improved",
                "Worsened",
                "Tied",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.8f}")
    )

    print("\nV6 AGRICULTURAL TRADEOFFS: CLIMATE SHIFT\n")

    shifted_tradeoffs = tradeoffs[tradeoffs["Condition"] == "Climate Shift"]

    print(
        shifted_tradeoffs[
            [
                "Baseline",
                "YieldChangePercent",
                "WaterSavingsPercent",
                "WaterSavedM3PerHa",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.6f}")
    )

    primary = comparisons[
        (comparisons["Condition"] == "Climate Shift")
        & (comparisons["Baseline"] == "Static")
    ].iloc[0]

    print("\nPRIMARY COMPARISON")

    print("Static mean regret:", f"{primary['BaselineMeanRegret']:.10f}")

    print("V6 mean regret:", f"{primary['CandidateMeanRegret']:.10f}")

    print("Regret reduction:", f"{primary['RegretReductionPercent']:.6f}%")

    print("Improved contexts:", primary["Improved"])

    print("Worsened contexts:", primary["Worsened"])

    print("Tied contexts:", primary["Tied"])

    verify_manifest(ROOT)

    verify_manifest(BASELINES)

    verify_live_sources()

    assert sha256(recommendations_path) == (recommendation_hash)

    metadata = {
        "Version": "V6",
        "Methods": METHODS,
        "MethodCount": len(METHODS),
        "IndependentLocations": 6,
        "LocationYearClusters": 24,
        "DecisionContexts": 216,
        "ClimateShiftContexts": 192,
        "HistoricalContexts": 24,
        "TotalDecisionEvaluations": len(decisions),
        "TotalCandidateScores": 2376 * len(METHODS),
        "PrimaryMetric": "Mean decision regret",
        "PrimaryCondition": "Climate Shift",
        "PrimaryBaseline": "Static",
        "PrimaryCandidate": CANDIDATE,
        "PrimaryBaselineMeanRegret": float(primary["BaselineMeanRegret"]),
        "PrimaryCandidateMeanRegret": float(primary["CandidateMeanRegret"]),
        "PrimaryMeanRegretImprovement": float(primary["MeanRegretImprovement"]),
        "PrimaryRegretReductionPercent": (
            float(primary["RegretReductionPercent"])
            if np.isfinite(primary["RegretReductionPercent"])
            else None
        ),
        "PrimaryImprovedContexts": int(primary["Improved"]),
        "PrimaryWorsenedContexts": int(primary["Worsened"]),
        "PrimaryTiedContexts": int(primary["Tied"]),
        "ModelsRetrained": False,
        "HyperparametersChanged": False,
        "OutcomesLoadedDuringInference": False,
        "StatisticalAnalysisPerformed": False,
        "BlindRecommendationsSHA256": (recommendation_hash),
        "DecisionsSHA256": sha256(OUTPUT / "independent_decisions.csv"),
        "V6ManifestSHA256": sha256(ROOT / "manifest.json"),
        "BaselineManifestSHA256": sha256(BASELINES / "manifest.json"),
        "EvaluationTimestampUTC": (datetime.now(UTC).isoformat()),
        "RuntimeSeconds": (time.perf_counter() - total_start),
    }

    with open(OUTPUT / "evaluation_metadata.json", "w") as file:
        json.dump(metadata, file, indent=2)

    print("\nEVALUATION METADATA")

    print(json.dumps(metadata, indent=2))

    print("\nTotal decisions:", len(decisions))

    print("\nSaved results:", OUTPUT)

    print("\nAGRISHIELD V6 INDEPENDENT EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
