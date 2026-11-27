import json
from pathlib import Path

import numpy as np
import pandas as pd

from adaptive_selector import AdaptiveSelector
from baselines import error_driven_selection
from context_bcdr import CONTEXT_FEATURES, GROUP_COLUMNS
from decision_evaluation import evaluate_decisions
from seasonal_models import MODULES, SeasonalAgriShield

RESULTS = Path("results_v2")
CACHE = RESULTS / "nested_cache"

YEARS = list(range(2016, 2022))

with open(RESULTS / "best_selector_parameters.json") as file:
    parameters = json.load(file)

development = pd.read_csv("data/expanded_development_standardized.csv")

historical = pd.read_csv("data/seasonal_features.csv")

historical["Scenario"] = "historical"

base_model = SeasonalAgriShield()
base_model.load()

records = []


def add_results(data, method):

    data = data.copy()
    data["Method"] = method
    records.append(data)


def configuration_name(modules):

    if not modules:
        return "None"

    return "|".join(f"{module}:1.00" for module in MODULES if module in modules)


def get_configuration(data, name):

    selected = data[data["Configuration"] == name].copy()

    assert len(selected) == 27

    return selected


def rank_configurations(training):

    shifted = training[training["Scenario"] != "historical"]

    clustered = shifted.groupby(["Configuration", "Region", "Year"])[
        "RegretImprovement"
    ].mean()

    rankings = (
        clustered.groupby("Configuration").agg(["mean", "std", "count"]).reset_index()
    )

    rankings["Uncertainty"] = rankings["std"].fillna(0) / np.sqrt(rankings["count"])

    rankings["Score"] = rankings["mean"] - 0.5 * rankings["Uncertainty"]

    rankings["RepairCount"] = rankings["Configuration"].apply(
        lambda x: 0 if x == "None" else len(x.split("|"))
    )

    return rankings.sort_values(["Score", "RepairCount"], ascending=[False, True])


for year in YEARS:
    print(f"\nEVALUATION YEAR: {year}")

    training = pd.read_csv(CACHE / f"inner_training_{year}.csv", keep_default_na=False)

    evaluation = pd.read_csv(
        CACHE / f"outer_evaluation_{year}.csv", keep_default_na=False
    )

    rankings = rank_configurations(training)

    binary = rankings[
        rankings["Configuration"].apply(
            lambda x: (
                x == "None" or all(part.endswith(":1.00") for part in x.split("|"))
            )
        )
    ]

    # 1. Static model

    add_results(get_configuration(evaluation, "None"), "Static")

    # 2. Random binary repair

    random_pairs = binary[binary["RepairCount"] == 2]["Configuration"]

    random_data = evaluation[evaluation["Configuration"].isin(random_pairs)]

    assert len(random_pairs) == 6

    random_average = random_data.groupby(GROUP_COLUMNS, as_index=False).agg(
        Regret=("Regret", "mean"),
        SelectedYield=("SelectedYield", "mean"),
        SelectedWater=("SelectedWater", "mean"),
        SelectedUtility=("SelectedUtility", "mean"),
        UtilityError=("UtilityError", "mean"),
        RepairCount=("RepairCount", "mean"),
    )

    add_results(random_average, "Random")

    # 3. Error-driven repair

    repair_training = development[development["Year"] != year]

    historical_training = historical[
        historical["Year"].between(2016, 2021) & (historical["Year"] != year)
    ]

    error_modules = error_driven_selection(
        base_model, historical_training, repair_training, budget=2
    )

    # Support functions returning a tuple
    # of selected modules and diagnostics.

    if isinstance(error_modules, tuple):
        error_modules = error_modules[0]

    error_name = configuration_name(error_modules)

    add_results(get_configuration(evaluation, error_name), "Error-driven")

    # 4. Greedy decision-focused repair

    mean_improvements = (
        training[training["Scenario"] != "historical"]
        .groupby("Configuration")["RegretImprovement"]
        .mean()
    )

    selected_modules = []
    current_improvement = 0.0

    for _ in range(2):
        candidates = []

        for module in MODULES:
            if module in selected_modules:
                continue

            candidate = selected_modules + [module]

            name = configuration_name(candidate)

            candidates.append((mean_improvements[name], module))

        best_improvement, best_module = max(candidates)

        if best_improvement <= current_improvement:
            break

        selected_modules.append(best_module)
        current_improvement = best_improvement

    greedy_name = configuration_name(selected_modules)

    add_results(get_configuration(evaluation, greedy_name), "Greedy")

    # 5. Global binary BCDR

    binary_name = binary.iloc[0]["Configuration"]

    add_results(get_configuration(evaluation, binary_name), "Global Binary BCDR")

    # 6. Global partial-strength BCDR

    partial_name = rankings.iloc[0]["Configuration"]

    add_results(get_configuration(evaluation, partial_name), "Global Partial BCDR")

    # 7. Soil moisture-only repair

    add_results(
        get_configuration(evaluation, "soil_moisture:1.00"), "Soil Moisture Only"
    )

    # 8. Full retraining

    print("Training full-retraining baseline")

    original_training = historical[historical["Year"] <= 2015]

    full_training = pd.concat([original_training, repair_training], ignore_index=True)

    hyperparameters = {
        module: {target: model.get_params() for target, model in models.items()}
        for module, models in base_model.models.items()
    }

    # random_state is supplied by the constructor.

    for models in hyperparameters.values():
        for params in models.values():
            params.pop("random_state", None)

    full_model = SeasonalAgriShield(hyperparameters=hyperparameters)

    full_model.train(full_training)

    full_evaluation = pd.concat(
        [
            development[development["Year"] == year],
            historical[historical["Year"] == year],
        ],
        ignore_index=True,
    )

    full_results = evaluate_decisions(full_model, full_evaluation)

    full_results["RepairCount"] = 4

    add_results(full_results, "Full Retraining")

    # 9. Optimized adaptive BCDR

    selector = AdaptiveSelector(**parameters)
    selector.fit(training)

    contexts = evaluation[GROUP_COLUMNS + CONTEXT_FEATURES].drop_duplicates(
        GROUP_COLUMNS
    )

    adaptive_records = []

    for _, context in contexts.iterrows():
        selected, scores = selector.select(context.to_dict())

        name = scores.iloc[0]["Configuration"]

        mask = evaluation["Configuration"] == name

        for column in GROUP_COLUMNS:
            mask &= evaluation[column] == context[column]

        result = evaluation[mask].copy()

        assert len(result) == 1

        adaptive_records.append(result)

    adaptive_results = pd.concat(adaptive_records, ignore_index=True)

    add_results(adaptive_results, "Adaptive BCDR")

    print("Global binary:", binary_name)
    print("Global partial:", partial_name)
    print("Greedy:", greedy_name)
    print("Error-driven:", error_name)

    print("\nAdaptive selections:")

    print(adaptive_results["Configuration"].value_counts().to_string())

    print(f"\nCompleted year {year}")


results = pd.concat(records, ignore_index=True)

results["Condition"] = np.where(
    results["Scenario"] == "historical", "Historical", "Climate Shift"
)

assert len(results) == 1458

assert not results.duplicated(GROUP_COLUMNS + ["Method"]).any()

summary = results.groupby(["Condition", "Method"], as_index=False).agg(
    MeanRegret=("Regret", "mean"),
    MaxRegret=("Regret", "max"),
    MeanYield=("SelectedYield", "mean"),
    MeanWater=("SelectedWater", "mean"),
    MeanUtility=("SelectedUtility", "mean"),
    MeanRepairCount=("RepairCount", "mean"),
    Contexts=("Regret", "count"),
)

static = summary[summary["Method"] == "Static"][["Condition", "MeanRegret"]].rename(
    columns={"MeanRegret": "StaticRegret"}
)

summary = summary.merge(static, on="Condition")

summary["RegretReductionPercent"] = (
    100 * (summary["StaticRegret"] - summary["MeanRegret"]) / summary["StaticRegret"]
)

summary = summary.sort_values(["Condition", "MeanRegret"])

scenario_summary = results.groupby(["Scenario", "Method"], as_index=False).agg(
    MeanRegret=("Regret", "mean"),
    MeanYield=("SelectedYield", "mean"),
    MeanWater=("SelectedWater", "mean"),
)

results.to_csv(RESULTS / "adaptive_comparison_decisions.csv", index=False)

summary.to_csv(RESULTS / "adaptive_comparison_summary.csv", index=False)

scenario_summary.to_csv(RESULTS / "adaptive_comparison_scenarios.csv", index=False)

print("\nCLIMATE SHIFT PERFORMANCE\n")

print(summary[summary["Condition"] == "Climate Shift"].to_string(index=False))

print("\nHISTORICAL PERFORMANCE\n")

print(summary[summary["Condition"] == "Historical"].to_string(index=False))

print("\nTotal decision evaluations:", len(results))

print("\nCOMPARATIVE EVALUATION COMPLETE")
