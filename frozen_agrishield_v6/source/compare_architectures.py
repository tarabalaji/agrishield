import json
import time

import pandas as pd

from decision_evaluation import evaluate_decisions
from seasonal_models import SeasonalAgriShield

data = pd.read_csv("data/seasonal_features.csv")

train = data[data["Split"] == "train"].copy()

validation = data[data["Split"] == "validation"].copy()

with open("results/best_hyperparameters.json") as f:
    randomized_parameters = json.load(f)

with open("results/fine_tuned_hyperparameters.json") as f:
    bayesian_parameters = json.load(f)

architectures = {
    "Original": None,
    "Randomized": randomized_parameters,
    "Bayesian": bayesian_parameters,
}

prediction_records = []
decision_records = []

for name, parameters in architectures.items():
    print(f"\nTRAINING: {name}\n")

    model = SeasonalAgriShield(hyperparameters=parameters)

    start = time.perf_counter()

    model.train(train)

    training_time = time.perf_counter() - start

    metrics = model.evaluate(validation)
    metrics["Architecture"] = name

    prediction_records.append(metrics)

    decisions = evaluate_decisions(model, validation)

    decision_records.append(
        {
            "Architecture": name,
            "MeanRegret": decisions["Regret"].mean(),
            "MaxRegret": decisions["Regret"].max(),
            "MeanYield": decisions["SelectedYield"].mean(),
            "MeanWater": decisions["SelectedWater"].mean(),
            "MeanUtility": decisions["SelectedUtility"].mean(),
            "TrainingTime": training_time,
            "TotalTrees": sum(
                estimator.n_estimators
                for module in model.models.values()
                for estimator in module.values()
            ),
        }
    )

prediction_results = pd.concat(prediction_records, ignore_index=True)

decision_results = pd.DataFrame(decision_records)

print("\nPREDICTION MAE COMPARISON\n")

print(
    prediction_results.pivot(
        index="Target", columns="Architecture", values="MAE"
    ).to_string()
)

print("\nPREDICTION R2 COMPARISON\n")

print(
    prediction_results.pivot(
        index="Target", columns="Architecture", values="R2"
    ).to_string()
)

print("\nDECISION PERFORMANCE COMPARISON\n")

print(decision_results.sort_values("MeanRegret").to_string(index=False))

prediction_results.to_csv("results/architecture_prediction_comparison.csv", index=False)

decision_results.to_csv("results/architecture_decision_comparison.csv", index=False)
