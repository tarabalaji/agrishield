from pathlib import Path

import numpy as np
import pandas as pd

from adaptive_bcdr import (
    AdaptiveBCDR,
    AdaptiveRepairConfiguration,
    configuration_cost,
    configuration_name,
    generate_configurations,
    total_repair_strength,
)
from context_bcdr import CONTEXT_FEATURES, GROUP_COLUMNS
from decision_evaluation import evaluate_decisions
from optimizer import calculate_utility
from seasonal_models import SeasonalAgriShield

RESULTS_DIR = Path("results_v2/nested_cache")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

YEARS = list(range(2016, 2022))

YIELD_COL = "Dry yield (tonne/ha)"
WATER_COL = "Seasonal irrigation (mm)"

development = pd.read_csv("data/expanded_development_standardized.csv")

historical = pd.read_csv("data/seasonal_features.csv")

historical = historical[historical["Year"].isin(YEARS)].copy()

historical["Scenario"] = "historical"

evaluation_data = pd.concat([development, historical], ignore_index=True)

base_model = SeasonalAgriShield()
base_model.load()

configurations = generate_configurations(budget=2)


def evaluate_all(training_years, evaluation_year):

    training = development[development["Year"].isin(training_years)].copy()

    validation = (
        evaluation_data[evaluation_data["Year"] == evaluation_year]
        .copy()
        .reset_index(drop=True)
    )

    model = AdaptiveBCDR(base_model)
    model.fit_repairs(training)

    context = validation.groupby(GROUP_COLUMNS, as_index=False)[
        CONTEXT_FEATURES
    ].first()

    actual_utility = calculate_utility(validation[YIELD_COL], validation[WATER_COL])

    records = []

    for configuration in configurations:
        wrapped = AdaptiveRepairConfiguration(model, configuration)

        decisions = evaluate_decisions(wrapped, validation)

        predictions = wrapped.predict(validation)

        predicted_utility = calculate_utility(
            predictions[YIELD_COL], predictions[WATER_COL]
        )

        errors = validation[GROUP_COLUMNS].copy()

        errors["UtilityError"] = np.abs(actual_utility - predicted_utility)

        errors = errors.groupby(GROUP_COLUMNS, as_index=False)["UtilityError"].mean()

        decisions = decisions.merge(errors, on=GROUP_COLUMNS, validate="one_to_one")

        decisions = decisions.merge(context, on=GROUP_COLUMNS, validate="one_to_one")

        decisions["Configuration"] = configuration_name(configuration)

        decisions["RepairCount"] = configuration_cost(configuration)

        decisions["TotalRepairStrength"] = total_repair_strength(configuration)

        records.append(decisions)

    results = pd.concat(records, ignore_index=True)

    baseline = results[results["Configuration"] == "None"][
        GROUP_COLUMNS + ["Regret", "UtilityError"]
    ].rename(
        columns={"Regret": "BaselineRegret", "UtilityError": "BaselineUtilityError"}
    )

    results = results.merge(baseline, on=GROUP_COLUMNS, validate="many_to_one")

    results["RegretImprovement"] = results["BaselineRegret"] - results["Regret"]

    results["UtilityErrorImprovement"] = (
        results["BaselineUtilityError"] - results["UtilityError"]
    )

    assert len(results) == 3051

    assert not results.isna().any().any()

    return results


# Generate inner-fold data separately
# for each outer evaluation year.

for outer_year in YEARS:
    print(f"\nOUTER YEAR: {outer_year}")

    output = RESULTS_DIR / (f"inner_training_{outer_year}.csv")

    if output.exists():
        cached = pd.read_csv(output, keep_default_na=False)

        assert len(cached) == 15255
        assert outer_year not in cached["Year"].values

        print("Valid cache already exists")
        continue

    outer_training_years = [year for year in YEARS if year != outer_year]

    inner_records = []

    for inner_year in outer_training_years:
        inner_training_years = [
            year for year in outer_training_years if year != inner_year
        ]

        print(f"\nInner evaluation year: {inner_year}")

        print("Repair training years:", inner_training_years)

        results = evaluate_all(inner_training_years, inner_year)

        inner_records.append(results)

        print("Configuration evaluations:", len(results))

    inner_data = pd.concat(inner_records, ignore_index=True)

    assert len(inner_data) == 15255

    assert outer_year not in (inner_data["Year"].values)

    assert not inner_data.duplicated(GROUP_COLUMNS + ["Configuration"]).any()

    inner_data.to_csv(output, index=False)

    print("\nSaved:", output)

    print("Inner training evaluations:", len(inner_data))


# The existing six-fold results already
# contain the outer evaluation predictions.

outer_data = pd.read_csv("results_v2/adaptive_training.csv", keep_default_na=False)

for year in YEARS:
    fold = outer_data[outer_data["Year"] == year].copy()

    assert len(fold) == 3051

    fold.to_csv(RESULTS_DIR / f"outer_evaluation_{year}.csv", index=False)

print("\nNESTED CACHE COMPLETE")

print("Outer folds:", len(YEARS))

print("Inner folds:", len(YEARS) * 5)

print("Inner configuration evaluations:", len(YEARS) * 15255)

print("Outer configuration evaluations:", len(outer_data))

print("Cache directory:", RESULTS_DIR)
