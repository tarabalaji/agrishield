import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

INPUT = Path("results_v5/controller/outer_results")
OUTPUT = Path("results_v5/statistical_analysis")

OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42
N_BOOTSTRAP = 10000
EPSILON = 1e-10

KEYS = ["FoldID", "Region", "Year", "Scenario"]

CANDIDATES = [
    "Fixed Repair25",
    "Fixed Repair50",
    "Fixed Repair75",
    "V5.2 Residual Repair",
    "V5.3 Adaptive Controller",
    "Inner-Selected Fixed Blend",
]

BASELINES = [
    "Static",
    "Standard Full Retraining",
    "Temporal Full Retraining",
    "Direct Utility RF",
    "Direct Utility HGB",
    "Direct Utility Ensemble",
    "Direct Climate Only",
    "Marginal-Only Ensemble",
    "Gated BCDR",
    "Ungated Adaptive BCDR",
]


def cluster_bootstrap(data, cluster_column):

    clusters = data.groupby(cluster_column)["Difference"].agg(["sum", "count"])

    sums = clusters["sum"].to_numpy()
    counts = clusters["count"].to_numpy()

    n_clusters = len(clusters)

    rng = np.random.default_rng(SEED)

    indices = rng.integers(0, n_clusters, size=(N_BOOTSTRAP, n_clusters))

    bootstrap_means = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)

    lower, upper = np.percentile(bootstrap_means, [2.5, 97.5])

    return {
        "Clusters": n_clusters,
        "MeanDifference": data["Difference"].mean(),
        "CI_Lower": lower,
        "CI_Upper": upper,
        "BootstrapSE": bootstrap_means.std(ddof=1),
        "CIExcludesZero": bool(lower > 0 or upper < 0),
        "PositiveBootstrapFraction": (bootstrap_means > 0).mean(),
    }


def compare_methods(data, candidate, baseline):

    candidate_data = data[data["Method"] == candidate][KEYS + ["Regret"]].rename(
        columns={"Regret": "CandidateRegret"}
    )

    baseline_data = data[data["Method"] == baseline][KEYS + ["Regret"]].rename(
        columns={"Regret": "BaselineRegret"}
    )

    paired = candidate_data.merge(baseline_data, on=KEYS, validate="one_to_one")

    assert len(paired) == len(candidate_data)
    assert len(paired) == len(baseline_data)

    paired["Difference"] = paired["BaselineRegret"] - paired["CandidateRegret"]

    paired["LocationYear"] = (
        paired["Region"].astype(str) + "_" + paired["Year"].astype(str)
    )

    candidate_mean = paired["CandidateRegret"].mean()
    baseline_mean = paired["BaselineRegret"].mean()

    reduction = (
        100 * (baseline_mean - candidate_mean) / baseline_mean
        if baseline_mean > EPSILON
        else np.nan
    )

    result = {
        "Candidate": candidate,
        "Baseline": baseline,
        "Contexts": len(paired),
        "CandidateMeanRegret": candidate_mean,
        "BaselineMeanRegret": baseline_mean,
        "ReductionPercent": reduction,
        "Wins": (paired["Difference"] > EPSILON).sum(),
        "Losses": (paired["Difference"] < -EPSILON).sum(),
        "Ties": (paired["Difference"].abs() <= EPSILON).sum(),
    }

    # Primary clustering: location-year.
    # Sensitivity clustering: held-out outer fold.

    results = []

    for cluster in ["LocationYear", "FoldID"]:
        bootstrap = cluster_bootstrap(paired, cluster)

        results.append({**result, "ClusterType": cluster, **bootstrap})

    return results


def calculate_robustness(data):

    return data.groupby(["Scheme", "Condition", "Method"], as_index=False).agg(
        Contexts=("Regret", "size"),
        MeanRegret=("Regret", "mean"),
        MedianRegret=("Regret", "median"),
        StdRegret=("Regret", "std"),
        P90Regret=("Regret", lambda x: x.quantile(0.90)),
        P95Regret=("Regret", lambda x: x.quantile(0.95)),
        P99Regret=("Regret", lambda x: x.quantile(0.99)),
        MaxRegret=("Regret", "max"),
        MeanYield=("SelectedYield", "mean"),
        MeanWater=("SelectedWater", "mean"),
        OptimalDecisionRate=("Regret", lambda x: (x <= EPSILON).mean()),
    )


def calculate_tradeoffs(robustness):

    static = robustness[robustness["Method"] == "Static"][
        ["Scheme", "Condition", "MeanRegret", "MeanYield", "MeanWater", "MaxRegret"]
    ].rename(
        columns={
            "MeanRegret": "StaticRegret",
            "MeanYield": "StaticYield",
            "MeanWater": "StaticWater",
            "MaxRegret": "StaticMaxRegret",
        }
    )

    tradeoffs = robustness.merge(
        static, on=["Scheme", "Condition"], validate="many_to_one"
    )

    tradeoffs["RegretReductionPercent"] = (
        100
        * (tradeoffs["StaticRegret"] - tradeoffs["MeanRegret"])
        / tradeoffs["StaticRegret"].replace(0, np.nan)
    )

    tradeoffs["WaterSavingsPercent"] = (
        100
        * (tradeoffs["StaticWater"] - tradeoffs["MeanWater"])
        / tradeoffs["StaticWater"].replace(0, np.nan)
    )

    tradeoffs["YieldChangePercent"] = (
        100
        * (tradeoffs["MeanYield"] - tradeoffs["StaticYield"])
        / tradeoffs["StaticYield"].replace(0, np.nan)
    )

    tradeoffs["MaxRegretReductionPercent"] = (
        100
        * (tradeoffs["StaticMaxRegret"] - tradeoffs["MaxRegret"])
        / tradeoffs["StaticMaxRegret"].replace(0, np.nan)
    )

    # 1 mm of irrigation over 1 hectare = 10 cubic meters.

    tradeoffs["WaterSavingsM3PerHectare"] = 10 * (
        tradeoffs["StaticWater"] - tradeoffs["MeanWater"]
    )

    return tradeoffs


def calculate_architecture_rankings(tradeoffs):

    rankings = []

    for method in CANDIDATES + BASELINES:
        subset = tradeoffs[tradeoffs["Method"] == method]

        row = {"Method": method}

        for scheme in ["temporal", "geographic"]:
            shifted = subset[
                (subset["Scheme"] == scheme) & (subset["Condition"] == "Climate Shift")
            ].iloc[0]

            historical = subset[
                (subset["Scheme"] == scheme) & (subset["Condition"] == "Historical")
            ].iloc[0]

            prefix = scheme.capitalize()

            row[f"{prefix}ShiftedRegret"] = shifted["MeanRegret"]

            row[f"{prefix}HistoricalRegret"] = historical["MeanRegret"]

            row[f"{prefix}HistoricalPenalty"] = max(
                0, historical["MeanRegret"] - historical["StaticRegret"]
            )

            row[f"{prefix}WaterSavingsPercent"] = shifted["WaterSavingsPercent"]

            row[f"{prefix}YieldChangePercent"] = shifted["YieldChangePercent"]

            row[f"{prefix}MaxRegret"] = shifted["MaxRegret"]

        row["CombinedShiftedRegret"] = (
            row["TemporalShiftedRegret"] + row["GeographicShiftedRegret"]
        ) / 2

        row["CombinedHistoricalPenalty"] = (
            row["TemporalHistoricalPenalty"] + row["GeographicHistoricalPenalty"]
        ) / 2

        row["SelectionObjective"] = (
            row["CombinedShiftedRegret"] + row["CombinedHistoricalPenalty"]
        )

        row["WorstCaseRegret"] = max(
            row["TemporalMaxRegret"], row["GeographicMaxRegret"]
        )

        rankings.append(row)

    rankings = pd.DataFrame(rankings)

    rankings = rankings.sort_values(
        ["SelectionObjective", "WorstCaseRegret"]
    ).reset_index(drop=True)

    rankings.insert(0, "Rank", np.arange(1, len(rankings) + 1))

    return rankings


def main():

    start = time.perf_counter()

    data = pd.read_csv(INPUT / "outer_decisions.csv")

    assert len(data) == 16524

    assert data["FoldID"].nunique() == 19

    assert not data.duplicated(KEYS + ["Method"]).any()

    assert not data["Regret"].isna().any()

    assert (data["Regret"] >= -EPSILON).all()

    print("\nV5 STATISTICAL ANALYSIS")

    print("Decision evaluations:", len(data))
    print("Outer folds:", data["FoldID"].nunique())
    print("Bootstrap iterations:", N_BOOTSTRAP)

    comparisons = []

    method_pairs = [
        (candidate, baseline) for candidate in CANDIDATES for baseline in BASELINES
    ]

    method_pairs += list(combinations(CANDIDATES, 2))

    for scheme in ["temporal", "geographic"]:
        for condition in ["Climate Shift", "Historical"]:
            subset = data[(data["Scheme"] == scheme) & (data["Condition"] == condition)]

            print(f"\nANALYZING: {scheme} — {condition}")

            for candidate, baseline in method_pairs:
                results = compare_methods(subset, candidate, baseline)

                for result in results:
                    comparisons.append(
                        {"Scheme": scheme, "Condition": condition, **result}
                    )

    comparisons = pd.DataFrame(comparisons)

    robustness = calculate_robustness(data)

    tradeoffs = calculate_tradeoffs(robustness)

    rankings = calculate_architecture_rankings(tradeoffs)

    comparisons.to_csv(OUTPUT / "paired_bootstrap_comparisons.csv", index=False)

    robustness.to_csv(OUTPUT / "robustness_summary.csv", index=False)

    tradeoffs.to_csv(OUTPUT / "agricultural_tradeoffs.csv", index=False)

    rankings.to_csv(OUTPUT / "architecture_rankings.csv", index=False)

    print("\nARCHITECTURE RANKINGS")

    print(
        rankings[
            [
                "Rank",
                "Method",
                "TemporalShiftedRegret",
                "GeographicShiftedRegret",
                "CombinedShiftedRegret",
                "CombinedHistoricalPenalty",
                "SelectionObjective",
                "WorstCaseRegret",
            ]
        ].to_string(index=False)
    )

    print("\nCANDIDATES VS STATIC — CLIMATE SHIFT")

    primary = comparisons[
        (comparisons["Baseline"] == "Static")
        & (comparisons["Condition"] == "Climate Shift")
        & (comparisons["ClusterType"] == "LocationYear")
    ]

    print(
        primary[
            [
                "Scheme",
                "Candidate",
                "ReductionPercent",
                "MeanDifference",
                "CI_Lower",
                "CI_Upper",
                "CIExcludesZero",
                "Wins",
                "Losses",
                "Ties",
            ]
        ].to_string(index=False)
    )

    print("\nFIXED REPAIR25 VS STRONG BASELINES")

    strong = comparisons[
        (comparisons["Candidate"] == "Fixed Repair25")
        & (comparisons["Condition"] == "Climate Shift")
        & (comparisons["ClusterType"] == "LocationYear")
    ]

    print(
        strong[
            [
                "Scheme",
                "Baseline",
                "ReductionPercent",
                "CI_Lower",
                "CI_Upper",
                "CIExcludesZero",
            ]
        ].to_string(index=False)
    )

    print("\nAGRICULTURAL TRADEOFFS")

    print(
        tradeoffs[
            (tradeoffs["Condition"] == "Climate Shift")
            & tradeoffs["Method"].isin(CANDIDATES)
        ][
            [
                "Scheme",
                "Method",
                "RegretReductionPercent",
                "WaterSavingsPercent",
                "YieldChangePercent",
                "WaterSavingsM3PerHectare",
                "MaxRegretReductionPercent",
            ]
        ].to_string(index=False)
    )

    print("\nROBUSTNESS SUMMARY")

    print(
        robustness[
            (robustness["Condition"] == "Climate Shift")
            & robustness["Method"].isin(CANDIDATES + ["Static"])
        ][
            [
                "Scheme",
                "Method",
                "MeanRegret",
                "P95Regret",
                "P99Regret",
                "MaxRegret",
                "OptimalDecisionRate",
            ]
        ].to_string(index=False)
    )

    metadata = {
        "OuterFolds": int(data["FoldID"].nunique()),
        "DecisionEvaluations": len(data),
        "BootstrapIterations": N_BOOTSTRAP,
        "ConfidenceLevel": 0.95,
        "RandomSeed": SEED,
        "BootstrapComparisons": len(comparisons),
        "PrimaryCluster": "LocationYear",
        "SensitivityCluster": "FoldID",
        "SelectionObjective": (
            "Mean shifted regret across schemes + mean positive historical degradation"
        ),
        "RuntimeSeconds": time.perf_counter() - start,
    }

    with open(OUTPUT / "analysis_metadata.json", "w") as file:
        json.dump(metadata, file, indent=2)

    print("\nANALYSIS METADATA")

    print(json.dumps(metadata, indent=2))

    print("\nV5 STATISTICAL ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
