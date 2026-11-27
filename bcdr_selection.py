from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from bcdr import BCDR
from decision_evaluation import evaluate_decisions
from seasonal_models import MODULES, SeasonalAgriShield

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

BUDGET = 2
BETA = 0.5


class RepairConfiguration:
    def __init__(self, bcdr, selected_modules):

        self.bcdr = bcdr
        self.selected_modules = selected_modules

    def predict(self, data):

        return self.bcdr.predict(data, selected_modules=self.selected_modules)


def evaluate_configuration(bcdr, modules, data):

    model = RepairConfiguration(bcdr, modules)

    return evaluate_decisions(model, data)


def select_modules(bcdr, data, budget=BUDGET, beta=BETA):

    baseline = evaluate_configuration(bcdr, [], data)

    records = []

    for size in range(budget + 1):
        for subset in combinations(MODULES, size):
            repaired = evaluate_configuration(bcdr, list(subset), data)

            paired = baseline.merge(
                repaired,
                on=["Region", "Year", "Scenario"],
                suffixes=("_base", "_repair"),
                validate="one_to_one",
            )

            paired["Improvement"] = paired["Regret_base"] - paired["Regret_repair"]

            improvement = paired["Improvement"].mean()

            # Group related climate scenarios
            # by their underlying weather history
            grouped = paired.groupby(["Region", "Year"])["Improvement"].mean()

            uncertainty = grouped.std(ddof=1) / np.sqrt(len(grouped))

            score = improvement - beta * uncertainty

            records.append(
                {
                    "Modules": subset,
                    "Cost": size,
                    "MeanRegret": repaired["Regret"].mean(),
                    "Improvement": improvement,
                    "Uncertainty": uncertainty,
                    "Score": score,
                }
            )

    results = pd.DataFrame(records)

    results = results.sort_values(
        ["Score", "Cost"], ascending=[False, True]
    ).reset_index(drop=True)

    selected = list(results.iloc[0]["Modules"])

    return selected, results


if __name__ == "__main__":
    data = pd.read_csv("data/shifted_seasonal_features.csv")

    repair_data = data[(data["Split"] == "adaptation") & (data["Year"] <= 2020)].copy()

    selection_data = data[
        (data["Split"] == "adaptation") & (data["Year"] == 2021)
    ].copy()

    base_model = SeasonalAgriShield()
    base_model.load()

    bcdr = BCDR(base_model)
    bcdr.fit_repairs(repair_data)

    selected, results = select_modules(bcdr, selection_data)

    print("\nCOUNTERFACTUAL REPAIR RESULTS\n")

    print(results.to_string(index=False))

    print("\nBCDR SELECTED MODULES:")

    print(selected)

    print("\nBASELINE REGRET:")

    baseline = evaluate_configuration(bcdr, [], selection_data)

    print(baseline["Regret"].mean())

    print("\nBCDR REGRET:")

    repaired = evaluate_configuration(bcdr, selected, selection_data)

    print(repaired["Regret"].mean())

    results.to_csv(RESULTS_DIR / "bcdr_selection.csv", index=False)
