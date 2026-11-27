import json

import pandas as pd

from baselines import error_driven_selection, greedy_selection
from bcdr import BCDR
from bcdr_selection import RepairConfiguration, select_modules
from decision_evaluation import evaluate_decisions
from seasonal_models import MODULES, SeasonalAgriShield

historical = pd.read_csv("data/seasonal_features.csv")

shifted = pd.read_csv("data/shifted_seasonal_features.csv")

historical_train = historical[historical["Split"] == "train"].copy()

historical_selection = historical[historical["Year"] == 2021].copy()

repair_data = shifted[shifted["Year"].between(2019, 2020)].copy()

shifted_selection = shifted[shifted["Year"] == 2021].copy()

base_model = SeasonalAgriShield()
base_model.load()

bcdr = BCDR(base_model)
bcdr.fit_repairs(repair_data)

selected, _ = select_modules(bcdr, shifted_selection, budget=2, beta=0.5)

greedy_modules = greedy_selection(bcdr, shifted_selection, budget=2)

error_modules = error_driven_selection(
    base_model, historical_selection, shifted_selection, budget=2
)

with open("results/fine_tuned_hyperparameters.json") as f:
    parameters = json.load(f)

full_model = SeasonalAgriShield(hyperparameters=parameters)

full_training_data = pd.concat([historical_train, repair_data], ignore_index=True)

full_model.train(full_training_data)

models = {
    "Static": base_model,
    "BCDR": RepairConfiguration(bcdr, selected),
    "Greedy": RepairConfiguration(bcdr, greedy_modules),
    "Error-driven": RepairConfiguration(bcdr, error_modules),
    "All-module repair": RepairConfiguration(bcdr, list(MODULES)),
    "Full Retraining": full_model,
}

datasets = {"Historical": historical_selection, "Climate Shift": shifted_selection}

records = []

for condition, data in datasets.items():
    for name, model in models.items():
        decisions = evaluate_decisions(model, data)

        records.append(
            {
                "Condition": condition,
                "Method": name,
                "MeanRegret": decisions["Regret"].mean(),
                "MaxRegret": decisions["Regret"].max(),
                "MeanYield": decisions["SelectedYield"].mean(),
                "MeanWater": decisions["SelectedWater"].mean(),
                "MeanUtility": decisions["SelectedUtility"].mean(),
            }
        )

results = pd.DataFrame(records)

comparison = results.pivot(
    index="Method", columns="Condition", values="MeanRegret"
).reset_index()

static_historical = comparison.loc[comparison["Method"] == "Static", "Historical"].iloc[
    0
]

static_shifted = comparison.loc[comparison["Method"] == "Static", "Climate Shift"].iloc[
    0
]

comparison["HistoricalRegretChangePercent"] = (
    (comparison["Historical"] - static_historical) / static_historical * 100
)

comparison["ShiftedRegretReductionPercent"] = (
    1 - comparison["Climate Shift"] / static_shifted
) * 100

print("\nHISTORICAL RETENTION RESULTS\n")
print(results.to_string(index=False))

print("\nRETENTION COMPARISON\n")
print(comparison.to_string(index=False))

results.to_csv("results/historical_retention.csv", index=False)

comparison.to_csv("results/historical_retention_summary.csv", index=False)
