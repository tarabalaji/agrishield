import json
import time

import pandas as pd

from decision_evaluation import evaluate_decisions
from seasonal_models import SeasonalAgriShield

historical = pd.read_csv("data/seasonal_features.csv")

shifted = pd.read_csv("data/shifted_seasonal_features.csv")

historical_train = historical[historical["Split"] == "train"].copy()

repair_data = shifted[shifted["Year"].between(2019, 2020)].copy()

selection_data = shifted[shifted["Year"] == 2021].copy()

training_data = pd.concat([historical_train, repair_data], ignore_index=True)

with open("results/fine_tuned_hyperparameters.json") as f:
    parameters = json.load(f)

model = SeasonalAgriShield(hyperparameters=parameters)

print("\nFULL RETRAINING")
print("Historical samples:", len(historical_train))
print("Adaptation samples:", len(repair_data))
print("Total training samples:", len(training_data))

start = time.perf_counter()

model.train(training_data)

training_time = time.perf_counter() - start

print("\nPREDICTION PERFORMANCE\n")

metrics = model.evaluate(selection_data)

print(metrics.to_string(index=False))

decisions = evaluate_decisions(model, selection_data)

summary = pd.DataFrame(
    [
        {
            "Method": "Full Retraining",
            "MeanRegret": decisions["Regret"].mean(),
            "MaxRegret": decisions["Regret"].max(),
            "MeanYield": decisions["SelectedYield"].mean(),
            "MeanWater": decisions["SelectedWater"].mean(),
            "MeanUtility": decisions["SelectedUtility"].mean(),
            "TrainingTime": training_time,
            "TrainingSamples": len(training_data),
        }
    ]
)

print("\nFULL RETRAINING RESULTS\n")
print(summary.to_string(index=False))

decisions.to_csv("results/full_retraining_decisions.csv", index=False)

summary.to_csv("results/full_retraining_summary.csv", index=False)

metrics.to_csv("results/full_retraining_predictions.csv", index=False)
