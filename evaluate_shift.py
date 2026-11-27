from pathlib import Path

import pandas as pd

from decision_evaluation import evaluate_decisions
from seasonal_models import SeasonalAgriShield

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def main():

    historical = pd.read_csv("data/seasonal_features.csv")

    shifted = pd.read_csv("data/shifted_seasonal_features.csv")

    historical = historical[historical["Split"] == "adaptation"].copy()

    shifted = shifted[shifted["Split"] == "adaptation"].copy()

    historical["Scenario"] = "historical"

    data = pd.concat([historical, shifted], ignore_index=True)

    model = SeasonalAgriShield()
    model.load()

    decision_results = []
    prediction_results = []

    for scenario, group in data.groupby("Scenario"):
        print(f"\nEVALUATING: {scenario.upper()}")

        # Evaluate prediction accuracy
        metrics = model.evaluate(group)

        metrics["Scenario"] = scenario

        prediction_results.append(metrics)

        print(metrics.to_string(index=False))

        # Evaluate irrigation decisions
        decisions = evaluate_decisions(model, group)

        decision_results.append(decisions)

        print("\nMean regret:", decisions["Regret"].mean())

        print("Maximum regret:", decisions["Regret"].max())

    decisions = pd.concat(decision_results, ignore_index=True)

    predictions = pd.concat(prediction_results, ignore_index=True)

    summary = decisions.groupby("Scenario").agg(
        MeanRegret=("Regret", "mean"),
        MaxRegret=("Regret", "max"),
        MeanYield=("SelectedYield", "mean"),
        MeanWater=("SelectedWater", "mean"),
        MeanUtility=("SelectedUtility", "mean"),
        OptimalUtility=("OptimalUtility", "mean"),
    )

    summary["RelativeUtility"] = (
        summary["MeanUtility"] / summary["OptimalUtility"]
    ) * 100

    print("\nSTATIC MODEL BASELINE\n")

    print(summary.to_string())

    print("\nREGRET BY REGION AND SCENARIO\n")

    print(
        decisions.pivot_table(
            index="Region", columns="Scenario", values="Regret", aggfunc="mean"
        ).to_string()
    )

    decisions.to_csv(RESULTS_DIR / "static_decisions.csv", index=False)

    predictions.to_csv(RESULTS_DIR / "static_predictions.csv", index=False)

    summary.to_csv(RESULTS_DIR / "static_summary.csv")


if __name__ == "__main__":
    main()
