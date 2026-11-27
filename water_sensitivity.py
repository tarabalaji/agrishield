import pandas as pd

from bcdr import BCDR
from bcdr_selection import RepairConfiguration, select_modules
from decision_evaluation import evaluate_decisions
from seasonal_models import SeasonalAgriShield

data = pd.read_csv("data/shifted_seasonal_features.csv")

repair_data = data[data["Year"].between(2019, 2020)].copy()

selection_data = data[data["Year"] == 2021].copy()

base_model = SeasonalAgriShield()
base_model.load()

bcdr = BCDR(base_model)
bcdr.fit_repairs(repair_data)

selected, _ = select_modules(bcdr, selection_data, budget=2, beta=0.5)

models = {
    "Static": RepairConfiguration(bcdr, []),
    "BCDR": RepairConfiguration(bcdr, selected),
}

WATER_WEIGHTS = [0, 0.25, 0.5, 1.0, 2.0]

records = []

for weight in WATER_WEIGHTS:
    for name, model in models.items():
        decisions = evaluate_decisions(model, selection_data, water_weight=weight)

        records.append(
            {
                "WaterWeight": weight,
                "Method": name,
                "MeanRegret": decisions["Regret"].mean(),
                "MaxRegret": decisions["Regret"].max(),
                "MeanYield": decisions["SelectedYield"].mean(),
                "MeanWater": decisions["SelectedWater"].mean(),
                "MeanUtility": decisions["SelectedUtility"].mean(),
            }
        )

results = pd.DataFrame(records)

print("\nWATER UTILITY SENSITIVITY\n")
print(results.to_string(index=False))

print("\nREGRET COMPARISON\n")
print(
    results.pivot(
        index="WaterWeight", columns="Method", values="MeanRegret"
    ).to_string()
)

print("\nIRRIGATION COMPARISON\n")
print(
    results.pivot(index="WaterWeight", columns="Method", values="MeanWater").to_string()
)

results.to_csv("results/water_sensitivity.csv", index=False)
