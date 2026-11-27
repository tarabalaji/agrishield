import json
import time

import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from bcdr import BCDR
from bcdr_selection import evaluate_configuration, select_modules
from seasonal_models import MODULES, SeasonalAgriShield

data = pd.read_csv("data/shifted_seasonal_features.csv")

repair_data = data[data["Year"].between(2019, 2020)].copy()

selection_data = data[data["Year"] == 2021].copy()

with open("results/best_repair_hyperparameters.json") as f:
    tuned_parameters = json.load(f)

base_model = SeasonalAgriShield()
base_model.load()

configurations = {"Original Repairs": None, "Optimized Repairs": tuned_parameters}

prediction_records = []
decision_records = []

for name, parameters in configurations.items():
    print(f"\nEVALUATING: {name}\n")

    bcdr = BCDR(base_model, hyperparameters=parameters)

    start = time.perf_counter()

    bcdr.fit_repairs(repair_data)

    repair_time = time.perf_counter() - start

    start = time.perf_counter()

    selected, selection_results = select_modules(
        bcdr, selection_data, budget=2, beta=0.5
    )

    selection_time = time.perf_counter() - start

    predictions = bcdr.predict(selection_data, selected_modules=selected)

    for module, config in MODULES.items():
        for target in config["targets"]:
            prediction_records.append(
                {
                    "Configuration": name,
                    "Module": module,
                    "Target": target,
                    "MAE": mean_absolute_error(
                        selection_data[target], predictions[target]
                    ),
                    "R2": r2_score(selection_data[target], predictions[target]),
                }
            )

    decisions = evaluate_configuration(bcdr, selected, selection_data)

    decision_records.append(
        {
            "Configuration": name,
            "SelectedModules": ", ".join(selected) or "None",
            "RepairCount": len(selected),
            "MeanRegret": decisions["Regret"].mean(),
            "MaxRegret": decisions["Regret"].max(),
            "MeanYield": decisions["SelectedYield"].mean(),
            "MeanWater": decisions["SelectedWater"].mean(),
            "MeanUtility": decisions["SelectedUtility"].mean(),
            "RepairTime": repair_time,
            "SelectionTime": selection_time,
            "TotalTime": repair_time + selection_time,
        }
    )

prediction_results = pd.DataFrame(prediction_records)

decision_results = pd.DataFrame(decision_records)

print("\nPREDICTION MAE COMPARISON\n")

print(
    prediction_results.pivot(
        index="Target", columns="Configuration", values="MAE"
    ).to_string()
)

print("\nPREDICTION R2 COMPARISON\n")

print(
    prediction_results.pivot(
        index="Target", columns="Configuration", values="R2"
    ).to_string()
)

print("\nDECISION PERFORMANCE COMPARISON\n")

print(decision_results.to_string(index=False))

prediction_results.to_csv("results/repair_prediction_comparison.csv", index=False)

decision_results.to_csv("results/repair_decision_comparison.csv", index=False)
