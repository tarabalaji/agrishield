from itertools import combinations

import pandas as pd

from bcdr import BCDR
from bcdr_selection import evaluate_configuration
from seasonal_models import MODULES, SeasonalAgriShield

data = pd.read_csv("data/shifted_seasonal_features.csv")

repair_data = data[data["Year"].between(2019, 2020)].copy()

selection_data = data[data["Year"] == 2021].copy()

base_model = SeasonalAgriShield()
base_model.load()

bcdr = BCDR(base_model)
bcdr.fit_repairs(repair_data)

records = []

for subset in combinations(MODULES, 2):
    decisions = evaluate_configuration(bcdr, list(subset), selection_data)

    records.append(
        {
            "Modules": ", ".join(subset),
            "MeanRegret": decisions["Regret"].mean(),
            "MaxRegret": decisions["Regret"].max(),
            "MeanYield": decisions["SelectedYield"].mean(),
            "MeanWater": decisions["SelectedWater"].mean(),
            "MeanUtility": decisions["SelectedUtility"].mean(),
        }
    )

results = pd.DataFrame(records)

print("\nALL RANDOM CONFIGURATIONS\n")
print(results.to_string(index=False))

print("\nEXPECTED RANDOM PERFORMANCE\n")

for column in results.select_dtypes(include="number").columns:
    print(f"{column}: {results[column].mean():.8f}")

print("\nRandom regret standard deviation:", results["MeanRegret"].std(ddof=0))

results.to_csv("results/random_baseline_all_pairs.csv", index=False)
