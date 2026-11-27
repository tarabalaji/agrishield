from pathlib import Path

import numpy as np
import pandas as pd

from adaptive_bcdr import (
    AdaptiveBCDR,
    AdaptiveRepairConfiguration,
    configuration_cost,
    configuration_name,
    generate_configurations,
    total_repair_strength,
)
from context_bcdr import CONTEXT_FEATURES, GROUP_COLUMNS
from decision_evaluation import evaluate_decisions
from optimizer import calculate_utility
from seasonal_models import SeasonalAgriShield

RESULTS_DIR = Path("results_v2")
RESULTS_DIR.mkdir(exist_ok=True)

YEARS = list(range(2016, 2022))

YIELD_COL = "Dry yield (tonne/ha)"
WATER_COL = "Seasonal irrigation (mm)"

development = pd.read_csv("data/expanded_development_standardized.csv")

historical = pd.read_csv("data/seasonal_features.csv")

historical = historical[historical["Year"].isin(YEARS)].copy()

historical["Scenario"] = "historical"

evaluation_data = pd.concat([development, historical], ignore_index=True)

base_model = SeasonalAgriShield()
base_model.load()

configurations = generate_configurations(budget=2)

records = []


def evaluate_configuration(model, configuration, data):

    wrapped = AdaptiveRepairConfiguration(model, configuration)

    decisions = evaluate_decisions(wrapped, data)

    predictions = wrapped.predict(data)

    actual_utility = calculate_utility(data[YIELD_COL], data[WATER_COL])

    predicted_utility = calculate_utility(
        predictions[YIELD_COL], predictions[WATER_COL]
    )

    errors = data[GROUP_COLUMNS].copy()

    errors["UtilityError"] = np.abs(actual_utility - predicted_utility)

    errors = errors.groupby(GROUP_COLUMNS, as_index=False)["UtilityError"].mean()

    return decisions.merge(errors, on=GROUP_COLUMNS, validate="one_to_one")


for held_out_year in YEARS:
    print(f"\nHELD-OUT YEAR: {held_out_year}")

    training = development[development["Year"] != held_out_year].copy()

    validation = (
        evaluation_data[evaluation_data["Year"] == held_out_year]
        .copy()
        .reset_index(drop=True)
    )

    model = AdaptiveBCDR(base_model)
    model.fit_repairs(training)

    context = validation.groupby(GROUP_COLUMNS, as_index=False)[
        CONTEXT_FEATURES
    ].first()

    baseline = evaluate_configuration(model, {}, validation)

    baseline = baseline[GROUP_COLUMNS + ["Regret", "UtilityError"]].rename(
        columns={"Regret": "BaselineRegret", "UtilityError": "BaselineUtilityError"}
    )

    for index, configuration in enumerate(configurations, start=1):
        decisions = evaluate_configuration(model, configuration, validation)

        decisions = decisions.merge(baseline, on=GROUP_COLUMNS, validate="one_to_one")

        decisions = decisions.merge(context, on=GROUP_COLUMNS, validate="one_to_one")

        decisions["Configuration"] = configuration_name(configuration)

        decisions["RepairCount"] = configuration_cost(configuration)

        decisions["TotalRepairStrength"] = total_repair_strength(configuration)

        decisions["RegretImprovement"] = (
            decisions["BaselineRegret"] - decisions["Regret"]
        )

        decisions["UtilityErrorImprovement"] = (
            decisions["BaselineUtilityError"] - decisions["UtilityError"]
        )

        records.append(decisions)

        if index % 20 == 0 or index == 113:
            print(f"Evaluated {index}/113 configurations")


results = pd.concat(records, ignore_index=True)

assert len(results) == 18306

assert not results.duplicated(GROUP_COLUMNS + ["Configuration"]).any()

assert not results.isna().any().any()

results["Condition"] = np.where(
    results["Scenario"] == "historical", "Historical", "Climate Shift"
)

summary = (
    results.groupby(["Condition", "Configuration"])
    .agg(
        MeanRegret=("Regret", "mean"),
        MaxRegret=("Regret", "max"),
        MeanImprovement=("RegretImprovement", "mean"),
        MeanUtilityError=("UtilityError", "mean"),
        MeanUtilityImprovement=("UtilityErrorImprovement", "mean"),
        RepairCount=("RepairCount", "first"),
        TotalRepairStrength=("TotalRepairStrength", "first"),
        PositiveCases=("RegretImprovement", lambda x: (x > 1e-10).sum()),
        NegativeCases=("RegretImprovement", lambda x: (x < -1e-10).sum()),
        TotalCases=("Regret", "count"),
    )
    .reset_index()
)

static = summary[summary["Configuration"] == "None"][
    ["Condition", "MeanRegret"]
].rename(columns={"MeanRegret": "StaticRegret"})

summary = summary.merge(static, on="Condition")

summary["RegretReductionPercent"] = (
    100
    * (summary["StaticRegret"] - summary["MeanRegret"])
    / summary["StaticRegret"].replace(0, np.nan)
)

summary = summary.sort_values(["Condition", "MeanRegret"])

results.to_csv(RESULTS_DIR / "adaptive_training.csv", index=False)

summary.to_csv(RESULTS_DIR / "adaptive_training_summary.csv", index=False)

shifted_summary = summary[summary["Condition"] == "Climate Shift"]

historical_summary = summary[summary["Condition"] == "Historical"]

print("\nTOP 15 CLIMATE-SHIFT CONFIGURATIONS\n")

print(shifted_summary.head(15).to_string(index=False))

print("\nTOP 10 HISTORICAL CONFIGURATIONS\n")

print(historical_summary.head(10).to_string(index=False))

print("\nSTATIC BASELINE\n")

print(summary[summary["Configuration"] == "None"].to_string(index=False))

print("\nDATASET STATISTICS")

print("Total evaluations:", len(results))

print("Unique contexts:", len(results[GROUP_COLUMNS].drop_duplicates()))

print("Unique configurations:", results["Configuration"].nunique())

print("Missing values:", results.isna().sum().sum())

print("\nADAPTIVE TRAINING COMPLETE")
