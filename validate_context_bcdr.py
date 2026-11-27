from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from baselines import error_driven_selection
from bcdr import BCDR
from bcdr_selection import evaluate_configuration
from context_bcdr import (
    CONTEXT_FEATURES,
    GROUP_COLUMNS,
    ContextBCDR,
    ContextRepairModel,
)
from decision_evaluation import evaluate_decisions
from seasonal_models import MODULES, SeasonalAgriShield

RESULTS_DIR = Path("results_v2")
RESULTS_DIR.mkdir(exist_ok=True)

YEARS = [2019, 2020, 2021]

shifted = pd.read_csv("data/shifted_seasonal_features.csv")

historical = pd.read_csv("data/seasonal_features.csv")

development = shifted[shifted["Year"].isin(YEARS)].copy()

historical_development = historical[historical["Year"].isin(YEARS)].copy()

historical_development["Scenario"] = "historical"

evaluation_data = pd.concat([development, historical_development], ignore_index=True)

base_model = SeasonalAgriShield()
base_model.load()

configurations = [subset for size in range(3) for subset in combinations(MODULES, size)]


def generate_inner_data(training_years):

    records = []

    for inner_year in training_years:
        repair_years = [year for year in training_years if year != inner_year]

        repair_data = development[development["Year"].isin(repair_years)]

        validation_data = evaluation_data[evaluation_data["Year"] == inner_year]

        repair_model = BCDR(base_model)
        repair_model.fit_repairs(repair_data)

        context = validation_data.groupby(GROUP_COLUMNS, as_index=False)[
            CONTEXT_FEATURES
        ].first()

        baseline = evaluate_configuration(repair_model, [], validation_data)

        baseline = baseline[GROUP_COLUMNS + ["Regret"]].rename(
            columns={"Regret": "BaselineRegret"}
        )

        for subset in configurations:
            decisions = evaluate_configuration(
                repair_model, list(subset), validation_data
            )

            decisions = decisions.merge(
                baseline, on=GROUP_COLUMNS, validate="one_to_one"
            )

            decisions = decisions.merge(
                context, on=GROUP_COLUMNS, validate="one_to_one"
            )

            decisions["Configuration"] = "|".join(subset) or "None"

            decisions["RepairCount"] = len(subset)

            decisions["RegretImprovement"] = (
                decisions["BaselineRegret"] - decisions["Regret"]
            )

            records.append(decisions)

    return pd.concat(records, ignore_index=True)


def select_global(inner_data):

    scores = []

    for name, group in inner_data.groupby("Configuration"):
        improvements = group.groupby(["Region", "Year"])["RegretImprovement"].mean()

        mean = improvements.mean()

        uncertainty = improvements.std(ddof=1) / np.sqrt(len(improvements))

        score = mean - 0.5 * uncertainty

        scores.append(
            {
                "Configuration": name,
                "Score": score,
                "RepairCount": (0 if name == "None" else len(name.split("|"))),
            }
        )

    rankings = pd.DataFrame(scores).sort_values(
        ["Score", "RepairCount"], ascending=[False, True]
    )

    best = rankings.iloc[0]["Configuration"]

    return [] if best == "None" else best.split("|")


def select_greedy(inner_data):

    means = inner_data.groupby("Configuration")["Regret"].mean()

    selected = []
    current_regret = means["None"]

    for _ in range(2):
        best_module = None
        best_regret = current_regret

        for module in MODULES:
            if module in selected:
                continue

            candidate = selected + [module]

            name = "|".join(m for m in MODULES if m in candidate)

            regret = means[name]

            if regret < best_regret:
                best_regret = regret
                best_module = module

        if best_module is None:
            break

        selected.append(best_module)
        current_regret = best_regret

    return selected


all_results = []
all_selections = []

for outer_year in YEARS:
    print(f"\nOUTER VALIDATION YEAR: {outer_year}")

    training_years = [year for year in YEARS if year != outer_year]

    inner_data = generate_inner_data(training_years)

    selector = ContextBCDR(
        bandwidth=2.0, shrinkage=0.5, beta=0.5, complexity_penalty=0.00005, budget=2
    )

    selector.fit(inner_data)

    repair_data = development[development["Year"].isin(training_years)]

    historical_reference = historical_development[
        historical_development["Year"].isin(training_years)
    ]

    outer_data = evaluation_data[evaluation_data["Year"] == outer_year].copy()

    repair_model = BCDR(base_model)
    repair_model.fit_repairs(repair_data)

    global_modules = select_global(inner_data)

    greedy_modules = select_greedy(inner_data)

    error_modules = error_driven_selection(
        base_model, historical_reference, repair_data
    )

    methods = {
        "Static": [],
        "Global BCDR": global_modules,
        "Soil moisture only": ["soil_moisture"],
        "Greedy": greedy_modules,
        "Error-driven": error_modules,
    }

    for method, modules in methods.items():
        decisions = evaluate_configuration(repair_model, modules, outer_data)

        decisions["Method"] = method

        decisions["SelectedModules"] = "|".join(modules) or "None"

        decisions["RepairCount"] = len(modules)

        all_results.append(decisions)

        print(f"{method}: {decisions['Regret'].mean():.8f}")

    context_model = ContextRepairModel(repair_model, selector)

    decisions = evaluate_decisions(context_model, outer_data)

    selections = pd.DataFrame(context_model.selection_log)

    decisions = decisions.merge(selections, on=GROUP_COLUMNS, validate="one_to_one")

    decisions["Method"] = "Context BCDR"

    all_results.append(decisions)
    all_selections.append(selections)

    print("Context BCDR:", f"{decisions['Regret'].mean():.8f}")


results = pd.concat(all_results, ignore_index=True)

selections = pd.concat(all_selections, ignore_index=True)

results["Condition"] = np.where(
    results["Scenario"] == "historical", "Historical", "Climate Shift"
)

assert len(results) == 486

summary = (
    results.groupby(["Condition", "Method"])
    .agg(
        MeanRegret=("Regret", "mean"),
        MaxRegret=("Regret", "max"),
        MeanYield=("SelectedYield", "mean"),
        MeanWater=("SelectedWater", "mean"),
        MeanUtility=("SelectedUtility", "mean"),
        MeanRepairCount=("RepairCount", "mean"),
        DecisionContexts=("Regret", "count"),
    )
    .reset_index()
)

static = summary[summary["Method"] == "Static"][["Condition", "MeanRegret"]].rename(
    columns={"MeanRegret": "StaticRegret"}
)

summary = summary.merge(static, on="Condition")

summary["RegretReductionPercent"] = (
    100
    * (summary["StaticRegret"] - summary["MeanRegret"])
    / summary["StaticRegret"].replace(0, np.nan)
)

summary = summary.sort_values(["Condition", "MeanRegret"])

year_summary = results.groupby(["Year", "Method"])["Regret"].mean().unstack()

selection_summary = selections["SelectedModules"].value_counts()

results.to_csv(RESULTS_DIR / "nested_validation_decisions.csv", index=False)

summary.to_csv(RESULTS_DIR / "nested_validation_summary.csv", index=False)

selections.to_csv(RESULTS_DIR / "nested_validation_selections.csv", index=False)

year_summary.to_csv(RESULTS_DIR / "nested_validation_years.csv")

print("\nNESTED VALIDATION SUMMARY\n")
print(summary.to_string(index=False))

print("\nYEAR-BY-YEAR REGRET\n")
print(year_summary.to_string())

print("\nCONTEXT REPAIR SELECTION FREQUENCY\n")
print(selection_summary.to_string())

print("\nNESTED VALIDATION COMPLETE")
