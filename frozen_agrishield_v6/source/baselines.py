import numpy as np
import pandas as pd

from bcdr_selection import evaluate_configuration, select_modules
from seasonal_models import MODULES

BUDGET = 2


def random_selection(budget=BUDGET, seed=42):

    rng = np.random.default_rng(seed)

    return rng.choice(list(MODULES), size=budget, replace=False).tolist()


def error_driven_selection(base_model, historical_data, shifted_data, budget=BUDGET):

    historical = base_model.evaluate(historical_data)
    shifted = base_model.evaluate(shifted_data)

    comparison = historical.merge(
        shifted, on=["Module", "Target"], suffixes=("_historical", "_shifted")
    )

    comparison["Deterioration"] = (
        comparison["MAE_shifted"] / comparison["MAE_historical"].clip(lower=1e-8) - 1
    )

    scores = comparison.groupby("Module")["Deterioration"].mean()

    scores = scores.sort_values(ascending=False)

    return scores[scores > 0].head(budget).index.tolist()


def greedy_selection(bcdr, data, budget=BUDGET):

    selected = []

    current_regret = evaluate_configuration(bcdr, selected, data)["Regret"].mean()

    for _ in range(budget):
        best_module = None
        best_regret = current_regret

        for module in MODULES:
            if module in selected:
                continue

            candidate = selected + [module]

            regret = evaluate_configuration(bcdr, candidate, data)["Regret"].mean()

            if regret < best_regret:
                best_regret = regret
                best_module = module

        if best_module is None:
            break

        selected.append(best_module)
        current_regret = best_regret

    return selected


def build_baselines(bcdr, historical_data, selection_data, budget=BUDGET):

    bcdr_selected, _ = select_modules(bcdr, selection_data, budget=budget)

    return {
        "Static": [],
        "Random": random_selection(budget),
        "Error-driven": error_driven_selection(
            bcdr.base_model, historical_data, selection_data, budget
        ),
        "Greedy": greedy_selection(bcdr, selection_data, budget),
        "All-module repair": list(MODULES),
        "BCDR": bcdr_selected,
    }


if __name__ == "__main__":
    from bcdr import BCDR
    from seasonal_models import SeasonalAgriShield

    historical = pd.read_csv("data/seasonal_features.csv")

    shifted = pd.read_csv("data/shifted_seasonal_features.csv")

    repair_data = shifted[shifted["Year"].between(2019, 2020)].copy()

    selection_data = shifted[shifted["Year"] == 2021].copy()

    historical_selection = historical[historical["Year"] == 2021].copy()

    base_model = SeasonalAgriShield()
    base_model.load()

    bcdr = BCDR(base_model)
    bcdr.fit_repairs(repair_data)

    configurations = build_baselines(bcdr, historical_selection, selection_data)

    records = []

    for method, modules in configurations.items():
        decisions = evaluate_configuration(bcdr, modules, selection_data)

        records.append(
            {
                "Method": method,
                "Modules": ", ".join(modules) or "None",
                "RepairCount": len(modules),
                "MeanRegret": decisions["Regret"].mean(),
                "MaxRegret": decisions["Regret"].max(),
                "MeanYield": decisions["SelectedYield"].mean(),
                "MeanWater": decisions["SelectedWater"].mean(),
                "MeanUtility": decisions["SelectedUtility"].mean(),
            }
        )

    results = pd.DataFrame(records)

    static_regret = results.loc[results["Method"] == "Static", "MeanRegret"].iloc[0]

    results["RegretReduction (%)"] = (1 - results["MeanRegret"] / static_regret) * 100

    results = results.sort_values("MeanRegret")

    print("\nBASELINE COMPARISON\n")

    print(results.to_string(index=False))

    results.to_csv("results/preliminary_baselines.csv", index=False)
