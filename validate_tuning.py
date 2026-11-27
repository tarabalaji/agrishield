import json
import time

import pandas as pd

from decision_evaluation import evaluate_decisions
from seasonal_models import SeasonalAgriShield

data = pd.read_csv("data/seasonal_features.csv")

train = data[data["Split"] == "train"].copy()

validation = data[data["Split"] == "validation"].copy()

with open("results/best_hyperparameters.json") as f:
    parameters = json.load(f)

original = SeasonalAgriShield()
original.load()

tuned = SeasonalAgriShield(hyperparameters=parameters)

print("\nTRAINING TUNED ARCHITECTURE\n")

start = time.perf_counter()

tuned.train(train)

training_time = time.perf_counter() - start

original_metrics = original.evaluate(validation)
tuned_metrics = tuned.evaluate(validation)

comparison = original_metrics.merge(
    tuned_metrics, on=["Module", "Target"], suffixes=("_Original", "_Tuned")
)

comparison["MAE_Reduction (%)"] = (
    1 - comparison["MAE_Tuned"] / comparison["MAE_Original"]
) * 100

print("\nPREDICTION ACCURACY COMPARISON\n")

print(comparison.to_string(index=False))

records = []

for name, model in [("Original", original), ("Tuned", tuned)]:
    decisions = evaluate_decisions(model, validation)

    records.append(
        {
            "Model": name,
            "MeanRegret": decisions["Regret"].mean(),
            "MaxRegret": decisions["Regret"].max(),
            "MeanYield": decisions["SelectedYield"].mean(),
            "MeanWater": decisions["SelectedWater"].mean(),
            "MeanUtility": decisions["SelectedUtility"].mean(),
        }
    )

results = pd.DataFrame(records)

print("\nDECISION PERFORMANCE COMPARISON\n")

print(results.to_string(index=False))

print("\nTuned training time:", training_time)

comparison.to_csv("results/tuned_prediction_comparison.csv", index=False)

results.to_csv("results/tuned_decision_comparison.csv", index=False)
