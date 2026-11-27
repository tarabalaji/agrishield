import pandas as pd

from bcdr import BCDR
from bcdr_selection import evaluate_configuration, select_modules
from seasonal_models import SeasonalAgriShield

data = pd.read_csv("data/shifted_seasonal_features.csv")

repair_data = data[data["Year"].between(2019, 2020)].copy()

selection_data = data[data["Year"] == 2021].copy()

base_model = SeasonalAgriShield()
base_model.load()

bcdr = BCDR(base_model)
bcdr.fit_repairs(repair_data)

BUDGETS = [0, 1, 2, 3, 4]
BETAS = [0, 0.25, 0.5, 1.0, 2.0]

baseline = evaluate_configuration(bcdr, [], selection_data)

baseline_regret = baseline["Regret"].mean()

records = []

for budget in BUDGETS:
    for beta in BETAS:
        selected, configurations = select_modules(
            bcdr, selection_data, budget=budget, beta=beta
        )

        decisions = evaluate_configuration(bcdr, selected, selection_data)

        mean_regret = decisions["Regret"].mean()

        records.append(
            {
                "Budget": budget,
                "Beta": beta,
                "SelectedModules": ", ".join(selected) or "None",
                "RepairCount": len(selected),
                "MeanRegret": mean_regret,
                "MaxRegret": decisions["Regret"].max(),
                "MeanYield": decisions["SelectedYield"].mean(),
                "MeanWater": decisions["SelectedWater"].mean(),
                "MeanUtility": decisions["SelectedUtility"].mean(),
                "Uncertainty": configurations.iloc[0]["Uncertainty"],
                "Score": configurations.iloc[0]["Score"],
                "RegretReductionPercent": (1 - mean_regret / baseline_regret) * 100,
            }
        )

results = pd.DataFrame(records)

print("\nSENSITIVITY ANALYSIS\n")
print(results.to_string(index=False))

print("\nREGRET BY BUDGET AND BETA\n")

print(results.pivot(index="Budget", columns="Beta", values="MeanRegret").to_string())

print("\nREPAIR COUNT BY BUDGET AND BETA\n")

print(results.pivot(index="Budget", columns="Beta", values="RepairCount").to_string())

results.to_csv("results/sensitivity_analysis.csv", index=False)
