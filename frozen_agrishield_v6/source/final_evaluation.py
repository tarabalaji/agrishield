import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from baselines import error_driven_selection, greedy_selection
from bcdr import BCDR
from bcdr_selection import RepairConfiguration, select_modules
from decision_evaluation import evaluate_decisions
from seasonal_models import MODULES, SeasonalAgriShield

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

historical = pd.read_csv("data/seasonal_features.csv")

shifted = pd.read_csv("data/shifted_seasonal_features.csv")

# Chronological experimental splits

historical_train = historical[historical["Split"] == "train"].copy()

historical_selection = historical[historical["Year"] == 2021].copy()

repair_data = shifted[shifted["Year"].between(2019, 2020)].copy()

selection_data = shifted[shifted["Year"] == 2021].copy()

historical_test = historical[historical["Year"].between(2022, 2025)].copy()

shifted_test = shifted[shifted["Year"].between(2022, 2025)].copy()

assert len(historical_train) == 528
assert len(repair_data) == 528
assert len(selection_data) == 264
assert len(historical_test) == 132
assert len(shifted_test) == 1056

# Load frozen historical model

base_model = SeasonalAgriShield()
base_model.load()

# Train candidate residual repairs

bcdr = BCDR(base_model)
bcdr.fit_repairs(repair_data)

# Select modules using 2021 data only

bcdr_modules, configurations = select_modules(bcdr, selection_data, budget=2, beta=0.5)

greedy_modules = greedy_selection(bcdr, selection_data, budget=2)

error_modules = error_driven_selection(
    base_model, historical_selection, selection_data, budget=2
)

print("\nFROZEN REPAIR CONFIGURATIONS\n")

print("BCDR:", bcdr_modules)
print("Greedy:", greedy_modules)
print("Error-driven:", error_modules)

# Full retraining baseline

with open("results/fine_tuned_hyperparameters.json") as f:
    parameters = json.load(f)

full_model = SeasonalAgriShield(hyperparameters=parameters)

full_model.train(pd.concat([historical_train, repair_data], ignore_index=True))

models = {
    "Static": base_model,
    "BCDR": RepairConfiguration(bcdr, bcdr_modules),
    "Greedy": RepairConfiguration(bcdr, greedy_modules),
    "Error-driven": RepairConfiguration(bcdr, error_modules),
    "All-module repair": RepairConfiguration(bcdr, list(MODULES)),
    "Full Retraining": full_model,
}

datasets = {"Historical": historical_test, "Climate Shift": shifted_test}

all_decisions = []
random_decisions = []

# Independent test evaluation

for condition, data in datasets.items():
    print(f"\nTEST CONDITION: {condition}")

    for name, model in models.items():
        decisions = evaluate_decisions(model, data, water_weight=0.5)

        decisions["Method"] = name
        decisions["Condition"] = condition

        all_decisions.append(decisions)

        print(f"{name}: {decisions['Regret'].mean():.8f}")

    # Exhaustive random repair baseline

    random_results = []

    for pair in combinations(MODULES, 2):
        model = RepairConfiguration(bcdr, list(pair))

        decisions = evaluate_decisions(model, data, water_weight=0.5)

        decisions["RepairPair"] = ", ".join(pair)
        decisions["Condition"] = condition

        random_results.append(decisions)

    random_results = pd.concat(random_results, ignore_index=True)

    random_decisions.append(random_results)

    expected_random = random_results.groupby(
        ["Region", "Year", "Scenario"], as_index=False
    ).mean(numeric_only=True)

    expected_random["Method"] = "Random"
    expected_random["Condition"] = condition

    all_decisions.append(expected_random)

results = pd.concat(all_decisions, ignore_index=True)

# Overall performance

summary = (
    results.groupby(["Condition", "Method"])
    .agg(
        DecisionScenarios=("Regret", "count"),
        MeanRegret=("Regret", "mean"),
        MaxRegret=("Regret", "max"),
        MeanYield=("SelectedYield", "mean"),
        MeanWater=("SelectedWater", "mean"),
        MeanUtility=("SelectedUtility", "mean"),
    )
    .reset_index()
)

for condition in datasets:
    mask = summary["Condition"] == condition

    static_regret = summary.loc[
        mask & (summary["Method"] == "Static"), "MeanRegret"
    ].iloc[0]

    static_water = summary.loc[
        mask & (summary["Method"] == "Static"), "MeanWater"
    ].iloc[0]

    static_yield = summary.loc[
        mask & (summary["Method"] == "Static"), "MeanYield"
    ].iloc[0]

    summary.loc[mask, "RegretReductionPercent"] = (
        100 * (1 - summary.loc[mask, "MeanRegret"] / static_regret)
        if static_regret > 0
        else np.nan
    )

    summary.loc[mask, "WaterReductionPercent"] = (
        100 * (1 - summary.loc[mask, "MeanWater"] / static_water)
        if static_water > 0
        else np.nan
    )

    summary.loc[mask, "YieldRetentionPercent"] = (
        100 * summary.loc[mask, "MeanYield"] / static_yield
        if static_yield > 0
        else np.nan
    )

summary = summary.sort_values(["Condition", "MeanRegret"])

# Performance by climate scenario

scenario_summary = (
    results.groupby(["Condition", "Scenario", "Method"])
    .agg(
        MeanRegret=("Regret", "mean"),
        MeanYield=("SelectedYield", "mean"),
        MeanWater=("SelectedWater", "mean"),
        MeanUtility=("SelectedUtility", "mean"),
    )
    .reset_index()
)

# Geographic performance

regional_summary = (
    results.groupby(["Condition", "Region", "Method"])
    .agg(
        MeanRegret=("Regret", "mean"),
        MeanYield=("SelectedYield", "mean"),
        MeanWater=("SelectedWater", "mean"),
        MeanUtility=("SelectedUtility", "mean"),
    )
    .reset_index()
)

# Save experimental outputs

results.to_csv(RESULTS_DIR / "final_decisions.csv", index=False)

summary.to_csv(RESULTS_DIR / "final_summary.csv", index=False)

scenario_summary.to_csv(RESULTS_DIR / "final_scenario_summary.csv", index=False)

regional_summary.to_csv(RESULTS_DIR / "final_regional_summary.csv", index=False)

pd.concat(random_decisions, ignore_index=True).to_csv(
    RESULTS_DIR / "final_random_pairs.csv", index=False
)

configurations.to_csv(RESULTS_DIR / "final_selection_configurations.csv", index=False)

# Print final results

print("\nINDEPENDENT TEST RESULTS\n")
print(summary.to_string(index=False))

print("\nCLIMATE SCENARIO REGRET\n")

print(
    scenario_summary[scenario_summary["Condition"] == "Climate Shift"]
    .pivot(index="Scenario", columns="Method", values="MeanRegret")
    .to_string()
)

print("\nREGIONAL REGRET\n")

print(
    regional_summary[regional_summary["Condition"] == "Climate Shift"]
    .pivot(index="Region", columns="Method", values="MeanRegret")
    .to_string()
)

print("\nFINAL EVALUATION COMPLETE")
