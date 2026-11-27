from itertools import combinations
from pathlib import Path

import pandas as pd

from bcdr import BCDR
from bcdr_selection import evaluate_configuration
from seasonal_models import MODULES, SeasonalAgriShield

RESULTS_DIR = Path("results_v2")
RESULTS_DIR.mkdir(exist_ok=True)

CONTEXT_FEATURES = [
    "MeanMinTemp",
    "MeanMaxTemp",
    "TotalPrecipitation",
    "TotalReferenceET",
    "HotDays",
    "DryDays",
    "MaxTemperature",
    "TemperatureVariability",
    "RegionCode",
]

GROUP_COLUMNS = ["Region", "Year", "Scenario"]

BUDGET = 2
YEARS = [2019, 2020, 2021]

shifted = pd.read_csv("data/shifted_seasonal_features.csv")

historical = pd.read_csv("data/seasonal_features.csv")

development = shifted[shifted["Year"].isin(YEARS)].copy()

historical_development = historical[historical["Year"].isin(YEARS)].copy()

historical_development["Scenario"] = "historical"

evaluation_data = pd.concat([development, historical_development], ignore_index=True)

base_model = SeasonalAgriShield()
base_model.load()

configurations = [
    subset for size in range(BUDGET + 1) for subset in combinations(MODULES, size)
]

records = []

for held_out_year in YEARS:
    print(f"\nHELD-OUT YEAR: {held_out_year}")

    repair_data = development[development["Year"] != held_out_year].copy()

    validation_data = evaluation_data[evaluation_data["Year"] == held_out_year].copy()

    bcdr = BCDR(base_model)
    bcdr.fit_repairs(repair_data)

    context = validation_data.groupby(GROUP_COLUMNS, as_index=False)[
        CONTEXT_FEATURES
    ].first()

    baseline = evaluate_configuration(bcdr, [], validation_data)

    baseline = baseline[GROUP_COLUMNS + ["Regret"]].rename(
        columns={"Regret": "BaselineRegret"}
    )

    for subset in configurations:
        name = "|".join(subset) or "None"

        decisions = evaluate_configuration(bcdr, list(subset), validation_data)

        decisions = decisions.merge(baseline, on=GROUP_COLUMNS, validate="one_to_one")

        decisions = decisions.merge(context, on=GROUP_COLUMNS, validate="one_to_one")

        decisions["Configuration"] = name
        decisions["RepairCount"] = len(subset)

        decisions["RegretImprovement"] = (
            decisions["BaselineRegret"] - decisions["Regret"]
        )

        records.append(decisions)

        print(f"{name}: {decisions['Regret'].mean():.8f}")

results = pd.concat(records, ignore_index=True)

assert len(results) == 891

assert not results.duplicated(GROUP_COLUMNS + ["Configuration"]).any()

assert not results[CONTEXT_FEATURES + ["RegretImprovement"]].isna().any().any()

summary = (
    results.groupby("Configuration")
    .agg(
        MeanRegret=("Regret", "mean"),
        MeanImprovement=("RegretImprovement", "mean"),
        ImprovementStd=("RegretImprovement", "std"),
        PositiveCases=("RegretImprovement", lambda x: (x > 1e-10).sum()),
        NegativeCases=("RegretImprovement", lambda x: (x < -1e-10).sum()),
        TotalCases=("Regret", "count"),
    )
    .reset_index()
)

summary["NeutralCases"] = (
    summary["TotalCases"] - summary["PositiveCases"] - summary["NegativeCases"]
)

summary = summary.sort_values("MeanRegret")

results.to_csv(RESULTS_DIR / "context_training.csv", index=False)

summary.to_csv(RESULTS_DIR / "context_training_summary.csv", index=False)

print("\nCONTEXT TRAINING SUMMARY\n")
print(summary.to_string(index=False))

print("\nDATASET STATISTICS")

print("Total rows:", len(results))

print("Unique decision contexts:", len(results[GROUP_COLUMNS].drop_duplicates()))

print("Repair configurations:", results["Configuration"].nunique())

print(
    "Underlying region-year groups:", len(results[["Region", "Year"]].drop_duplicates())
)

print("Missing values:", results.isna().sum().sum())

print("\nCONTEXT TRAINING COMPLETE")
