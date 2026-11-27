import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from adaptive_bcdr import (
    AdaptiveBCDR,
    configuration_cost,
    configuration_name,
    generate_configurations,
    total_repair_strength,
)
from adaptive_selector import AdaptiveSelector
from context_bcdr import CONTEXT_FEATURES, GROUP_COLUMNS
from seasonal_models import MODULES, SeasonalAgriShield

OUTPUT = Path("results_v3/nested")
CACHE = OUTPUT / "repair_cache"

CACHE.mkdir(parents=True, exist_ok=True)

YIELD = "Dry yield (tonne/ha)"
WATER = "Seasonal irrigation (mm)"

TARGETS = [target for config in MODULES.values() for target in config["targets"]]

dataset = pd.read_csv(OUTPUT / "indexed_development_data.csv").set_index(
    "RowID", drop=False
)

with open(OUTPUT / "outer_folds.json") as file:
    folds = json.load(file)

with open("results/fine_tuned_hyperparameters.json") as file:
    base_parameters = json.load(file)

with open("results_v2/best_selector_parameters.json") as file:
    selector_parameters = json.load(file)

configurations = generate_configurations(budget=2)

assert len(configurations) == 113


def utility(data):

    return data[YIELD].to_numpy() / 15.0 - 0.5 * data[WATER].to_numpy() / 1000.0


def prepare_data(row_ids):

    return dataset.loc[row_ids].copy().reset_index(drop=True)


def fit_base(data):

    model = SeasonalAgriShield(hyperparameters=base_parameters)

    model.train(data)

    return model


def fit_repair(base, data):

    shifted = data[data["Scenario"] != "historical"].copy()

    assert not shifted.empty

    model = AdaptiveBCDR(base)

    model.fit_repairs(shifted)

    return model


def evaluate_configurations(model, validation):

    validation = validation.sort_values(
        GROUP_COLUMNS + ["IrrigationTarget"]
    ).reset_index(drop=True)

    sizes = validation.groupby(GROUP_COLUMNS, sort=False).size()

    assert (sizes == 11).all()

    contexts = validation.groupby(GROUP_COLUMNS, sort=False, as_index=False)[
        CONTEXT_FEATURES
    ].first()

    actual = utility(validation).reshape(-1, 11)

    optimal_utility = actual.max(axis=1)

    inputs = validation.drop(columns=TARGETS, errors="ignore")

    records = []

    baseline_regret = None
    baseline_error = None

    for configuration in configurations:
        predictions = model.predict(inputs, repair_strengths=configuration)

        predicted = utility(predictions).reshape(-1, 11)

        selected = predicted.argmax(axis=1)

        selected_utility = actual[np.arange(len(actual)), selected]

        regret = optimal_utility - selected_utility

        error = np.abs(actual - predicted).mean(axis=1)

        if not configuration:
            baseline_regret = regret.copy()
            baseline_error = error.copy()

        result = contexts.copy()

        result["Configuration"] = configuration_name(configuration)

        result["RepairCount"] = configuration_cost(configuration)

        result["TotalRepairStrength"] = total_repair_strength(configuration)

        result["Regret"] = regret

        result["UtilityError"] = error

        result["BaselineRegret"] = baseline_regret

        result["BaselineUtilityError"] = baseline_error

        result["RegretImprovement"] = baseline_regret - regret

        result["UtilityErrorImprovement"] = baseline_error - error

        records.append(result)

    return pd.concat(records, ignore_index=True)


print("\nNESTED V3 REPAIR TRAINING")

total_start = time.perf_counter()

for fold_number, fold in enumerate(folds, start=1):
    fold_id = fold["FoldID"]

    folder = CACHE / fold_id

    folder.mkdir(parents=True, exist_ok=True)

    completion_file = folder / "complete.json"

    required_files = [
        "base_model.joblib",
        "repair_model.joblib",
        "selector.joblib",
        "inner_configurations.csv",
    ]

    if completion_file.exists() and all(
        (folder / name).exists() for name in required_files
    ):
        print(f"\nSKIPPING COMPLETED: {fold_id}")

        continue

    start = time.perf_counter()

    print(f"\nOUTER FOLD {fold_number}/{len(folds)}: {fold_id}")

    base_data = prepare_data(fold["BaseTrainingRows"])

    adaptation = prepare_data(fold["AdaptationTrainingRows"])

    validation = prepare_data(fold["ValidationRows"])

    group_column = "Year" if fold["Scheme"] == "temporal" else "Region"

    groups = adaptation[group_column]

    assert set(groups).isdisjoint(validation[group_column])

    assert set(base_data[group_column]).isdisjoint(validation[group_column])

    print("\nTraining outer base model")

    base = fit_base(base_data)

    splitter = GroupKFold(n_splits=5)

    inner_records = []

    for inner_number, (train_index, validation_index) in enumerate(
        splitter.split(adaptation, groups=groups), start=1
    ):
        inner_train = adaptation.iloc[train_index].copy().reset_index(drop=True)

        inner_validation = (
            adaptation.iloc[validation_index].copy().reset_index(drop=True)
        )

        held_out = set(inner_validation[group_column])

        assert held_out.isdisjoint(inner_train[group_column])

        print(f"\nInner fold {inner_number}/5")

        print("Held-out groups:", sorted(held_out))

        # Geographic inner folds must also
        # exclude held-out locations from
        # historical base model training.

        inner_base_data = base_data[~base_data[group_column].isin(held_out)].copy()

        if len(inner_base_data) == len(base_data):
            inner_base = base

        else:
            print("Retraining inner base model")

            inner_base = fit_base(inner_base_data)

        repair = fit_repair(inner_base, inner_train)

        results = evaluate_configurations(repair, inner_validation)

        results["InnerFold"] = inner_number

        inner_records.append(results)

        print("Configuration evaluations:", len(results))

    inner_results = pd.concat(inner_records, ignore_index=True)

    expected = adaptation["ContextID"].nunique() * len(configurations)

    assert len(inner_results) == expected

    assert not inner_results.duplicated(GROUP_COLUMNS + ["Configuration"]).any()

    assert not inner_results.isna().any().any()

    print("\nTraining outer repair selector")

    selector = AdaptiveSelector(**selector_parameters)

    selector.fit(inner_results)

    print("\nFitting final outer repair model")

    final_repair = fit_repair(base, adaptation)

    joblib.dump(base, folder / "base_model.joblib")

    joblib.dump(final_repair, folder / "repair_model.joblib")

    joblib.dump(selector, folder / "selector.joblib")

    inner_results.to_csv(folder / "inner_configurations.csv", index=False)

    runtime = time.perf_counter() - start

    with open(completion_file, "w") as file:
        json.dump(
            {
                "FoldID": fold_id,
                "Scheme": fold["Scheme"],
                "InnerFolds": 5,
                "Configurations": len(configurations),
                "ConfigurationEvaluations": len(inner_results),
                "RuntimeSeconds": runtime,
            },
            file,
            indent=4,
        )

    print(f"\nCOMPLETED {fold_id} | {runtime:.2f}s")


# Summarize completed folds.

summaries = []

for fold in folds:
    path = CACHE / fold["FoldID"] / "complete.json"

    if path.exists():
        with open(path) as file:
            summaries.append(json.load(file))

summary = pd.DataFrame(summaries)

summary.to_csv(OUTPUT / "nested_repair_summary.csv", index=False)

print("\nNESTED REPAIR SUMMARY\n")

print(summary.to_string(index=False))

print("\nCompleted outer folds:", len(summary))

print(
    "Total configuration-context evaluations:",
    summary["ConfigurationEvaluations"].sum(),
)

print("Total recorded runtime:", summary["RuntimeSeconds"].sum())

print("Current execution runtime:", time.perf_counter() - total_start)

print("\nNESTED REPAIR TRAINING COMPLETE")
