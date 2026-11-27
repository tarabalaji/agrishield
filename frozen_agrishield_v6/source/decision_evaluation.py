from pathlib import Path

import pandas as pd

from optimizer import calculate_utility
from seasonal_models import SeasonalAgriShield

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

YIELD_COL = "Dry yield (tonne/ha)"
WATER_COL = "Seasonal irrigation (mm)"


def evaluate_decisions(model, data, water_weight=0.5):

    data = data.reset_index(drop=True).copy()

    predictions = model.predict(data)

    data["PredictedYield"] = predictions[YIELD_COL]
    data["PredictedWater"] = predictions[WATER_COL]

    data["ActualUtility"] = calculate_utility(
        data[YIELD_COL], data[WATER_COL], water_weight=water_weight
    )

    data["PredictedUtility"] = calculate_utility(
        data["PredictedYield"], data["PredictedWater"], water_weight=water_weight
    )

    results = []

    group_columns = ["Region", "Year"]

    if "Scenario" in data.columns:
        group_columns.append("Scenario")

    for keys, group in data.groupby(group_columns):
        region, year = keys[:2]

        scenario = keys[2] if len(keys) == 3 else "historical"
        optimal = group.loc[group["ActualUtility"].idxmax()]

        selected = group.loc[group["PredictedUtility"].idxmax()]

        regret = optimal["ActualUtility"] - selected["ActualUtility"]

        results.append(
            {
                "Region": region,
                "Year": year,
                "Scenario": scenario,
                "OptimalTarget": optimal["IrrigationTarget"],
                "SelectedTarget": selected["IrrigationTarget"],
                "OptimalYield": optimal[YIELD_COL],
                "SelectedYield": selected[YIELD_COL],
                "OptimalWater": optimal[WATER_COL],
                "SelectedWater": selected[WATER_COL],
                "OptimalUtility": optimal["ActualUtility"],
                "SelectedUtility": selected["ActualUtility"],
                "Regret": regret,
            }
        )

    return pd.DataFrame(results)


if __name__ == "__main__":
    data = pd.read_csv("data/seasonal_features.csv")

    validation = data[data["Split"] == "validation"]

    model = SeasonalAgriShield()
    model.load()

    results = evaluate_decisions(model, validation)

    print("\nIRRIGATION DECISION RESULTS\n")

    print(results.to_string(index=False))

    print("\nSUMMARY METRICS")

    print("Mean regret:", results["Regret"].mean())

    print("Maximum regret:", results["Regret"].max())

    print(
        "Exact decision accuracy:",
        (results["OptimalTarget"] == results["SelectedTarget"]).mean(),
    )

    print("Mean optimal utility:", results["OptimalUtility"].mean())

    print("Mean selected utility:", results["SelectedUtility"].mean())

    print("\nMEAN REGRET BY REGION")

    print(results.groupby("Region")["Regret"].mean())

    results.to_csv(RESULTS_DIR / "historical_decisions.csv", index=False)
