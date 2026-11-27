import json
import time
from pathlib import Path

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
from adaptive_selector import AdaptiveContextModel, AdaptiveSelector
from context_bcdr import CONTEXT_FEATURES, GROUP_COLUMNS
from seasonal_models import MODULES, SeasonalAgriShield

OUTPUT = Path("results_v3/nested")
CACHE = OUTPUT / "proposal_cache"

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

base_cache = {}


def utility(data):

    return data[YIELD].to_numpy() / 15.0 - 0.5 * data[WATER].to_numpy() / 1000.0


def prepare_data(row_ids):

    return dataset.loc[row_ids].copy().reset_index(drop=True)


def fit_base(data):

    if data.empty:
        raise ValueError("No historical base training data.")

    key = tuple(sorted(data["RowID"]))

    if key not in base_cache:
        model = SeasonalAgriShield(hyperparameters=base_parameters)

        model.train(data)

        base_cache[key] = model

    return base_cache[key]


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

    assert (validation.groupby(GROUP_COLUMNS).size() == 11).all()

    contexts = validation.groupby(GROUP_COLUMNS, sort=False, as_index=False)[
        CONTEXT_FEATURES
    ].first()

    actual = utility(validation).reshape(-1, 11)

    optimal = actual.max(axis=1)

    inputs = validation.drop(columns=TARGETS, errors="ignore")

    records = []

    for configuration in configurations:
        predictions = model.predict(inputs, repair_strengths=configuration)

        predicted = utility(predictions).reshape(-1, 11)

        selected = predicted.argmax(axis=1)

        regret = optimal - actual[np.arange(len(actual)), selected]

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


def generate_proposals(base, repair, selector, validation):

    validation = validation.sort_values(
        GROUP_COLUMNS + ["IrrigationTarget"]
    ).reset_index(drop=True)

    inputs = validation.drop(columns=TARGETS, errors="ignore")

    adaptive = AdaptiveContextModel(repair, selector)

    static_predictions = base.predict(inputs)

    adaptive_predictions = adaptive.predict(inputs)

    static_utility = utility(static_predictions).reshape(-1, 11)

    adaptive_utility = utility(adaptive_predictions).reshape(-1, 11)

    actual = utility(validation).reshape(-1, 11)

    targets = validation["IrrigationTarget"].to_numpy().reshape(-1, 11)

    static_indices = static_utility.argmax(axis=1)

    adaptive_indices = adaptive_utility.argmax(axis=1)

    rows = np.arange(len(actual))

    optimal = actual.max(axis=1)

    static_regret = optimal - actual[rows, static_indices]

    adaptive_regret = optimal - actual[rows, adaptive_indices]

    result = validation[GROUP_COLUMNS].drop_duplicates().reset_index(drop=True)

    result["StaticTarget"] = targets[rows, static_indices]

    result["AdaptiveTarget"] = targets[rows, adaptive_indices]

    result["StaticRegret"] = static_regret

    result["AdaptiveRegret"] = adaptive_regret

    result["ActualGain"] = static_regret - adaptive_regret

    result["ProposedChange"] = result["StaticTarget"] != result["AdaptiveTarget"]

    result["TargetA"] = result[["StaticTarget", "AdaptiveTarget"]].min(axis=1)

    result["TargetB"] = result[["StaticTarget", "AdaptiveTarget"]].max(axis=1)

    result["Direction"] = np.sign(result["AdaptiveTarget"] - result["StaticTarget"])

    selection = pd.DataFrame(adaptive.selection_log)

    result = result.merge(
        selection[GROUP_COLUMNS + ["Configuration", "RepairCount"]],
        on=GROUP_COLUMNS,
        validate="one_to_one",
    )

    return result


print("\nCROSS-FITTED INTERVENTION PROPOSALS")

total_start = time.perf_counter()

for number, fold in enumerate(folds, start=1):
    fold_id = fold["FoldID"]

    folder = CACHE / fold_id

    folder.mkdir(parents=True, exist_ok=True)

    completion = folder / "complete.json"

    proposal_path = folder / "inner_proposals.csv"

    if completion.exists() and proposal_path.exists():
        print(f"\nSKIPPING {fold_id}")

        continue

    start = time.perf_counter()

    print(f"\nOUTER FOLD {number}/{len(folds)}: {fold_id}")

    base_data = prepare_data(fold["BaseTrainingRows"])

    adaptation = prepare_data(fold["AdaptationTrainingRows"])

    outer_validation = prepare_data(fold["ValidationRows"])

    group_column = "Year" if fold["Scheme"] == "temporal" else "Region"

    outer_groups = set(outer_validation[group_column])

    assert outer_groups.isdisjoint(adaptation[group_column])

    assert outer_groups.isdisjoint(base_data[group_column])

    splitter = GroupKFold(n_splits=5)

    records = []

    for inner_number, (train_index, validation_index) in enumerate(
        splitter.split(adaptation, groups=adaptation[group_column]), start=1
    ):
        inner_train = adaptation.iloc[train_index].copy().reset_index(drop=True)

        inner_validation = (
            adaptation.iloc[validation_index].copy().reset_index(drop=True)
        )

        held_out = set(inner_validation[group_column])

        assert held_out.isdisjoint(inner_train[group_column])

        inner_base_data = base_data[~base_data[group_column].isin(held_out)].copy()

        print(f"\nInner fold {inner_number}/5")

        # Generate selector training data using
        # another level of grouped cross-fitting.

        n_groups = inner_train[group_column].nunique()

        sub_splitter = GroupKFold(n_splits=min(3, n_groups))

        selector_records = []

        skipped_subfolds = 0

        for sub_number, (sub_train_index, sub_validation_index) in enumerate(
            sub_splitter.split(inner_train, groups=inner_train[group_column]), start=1
        ):
            sub_train = inner_train.iloc[sub_train_index].copy().reset_index(drop=True)

            sub_validation = (
                inner_train.iloc[sub_validation_index].copy().reset_index(drop=True)
            )

            sub_held_out = set(sub_validation[group_column])

            sub_base_data = inner_base_data[
                ~inner_base_data[group_column].isin(sub_held_out)
            ].copy()

            # Some geographic combinations
            # may exclude all historical sites.

            if sub_base_data.empty:
                skipped_subfolds += 1

                print(f"Subfold {sub_number}: skipped — no historical base data")

                continue

            assert held_out.isdisjoint(sub_train[group_column])

            assert held_out.isdisjoint(sub_base_data[group_column])

            assert sub_held_out.isdisjoint(sub_train[group_column])

            sub_base = fit_base(sub_base_data)

            sub_repair = fit_repair(sub_base, sub_train)

            evaluations = evaluate_configurations(sub_repair, sub_validation)

            selector_records.append(evaluations)

            print(f"Subfold {sub_number} complete | {len(evaluations)} evaluations")

        if not selector_records:
            raise RuntimeError("No valid selector training subfolds.")

        selector_data = pd.concat(selector_records, ignore_index=True)

        assert not selector_data.duplicated(GROUP_COLUMNS + ["Configuration"]).any()

        selector = AdaptiveSelector(**selector_parameters)

        selector.fit(selector_data)

        inner_base = fit_base(inner_base_data)

        inner_repair = fit_repair(inner_base, inner_train)

        proposals = generate_proposals(
            inner_base, inner_repair, selector, inner_validation
        )

        proposals["InnerFold"] = inner_number

        proposals["SkippedSubfolds"] = skipped_subfolds

        proposals["SelectorTrainingContexts"] = (
            selector_data[GROUP_COLUMNS].drop_duplicates().shape[0]
        )

        records.append(proposals)

        print("Proposed changes:", proposals["ProposedChange"].sum())

    results = pd.concat(records, ignore_index=True)

    assert len(results) == adaptation[GROUP_COLUMNS].drop_duplicates().shape[0]

    assert not results.duplicated(GROUP_COLUMNS).any()

    assert not results.isna().any().any()

    results.to_csv(proposal_path, index=False)

    runtime = time.perf_counter() - start

    with open(completion, "w") as file:
        json.dump(
            {
                "FoldID": fold_id,
                "Scheme": fold["Scheme"],
                "Contexts": len(results),
                "ProposedChanges": int(results["ProposedChange"].sum()),
                "BeneficialChanges": int((results["ActualGain"] > 1e-10).sum()),
                "HarmfulChanges": int((results["ActualGain"] < -1e-10).sum()),
                "SkippedSubfolds": int(
                    results.groupby("InnerFold")["SkippedSubfolds"].first().sum()
                ),
                "RuntimeSeconds": runtime,
            },
            file,
            indent=4,
        )

    print(f"\nCOMPLETED {fold_id} | {runtime:.2f}s")


summaries = []

for fold in folds:
    path = CACHE / fold["FoldID"] / "complete.json"

    if path.exists():
        with open(path) as file:
            summaries.append(json.load(file))

summary = pd.DataFrame(summaries)

summary.to_csv(OUTPUT / "nested_proposal_summary.csv", index=False)

print("\nNESTED PROPOSAL SUMMARY\n")

print(summary.to_string(index=False))

print("\nCompleted outer folds:", len(summary))

print("Total proposal contexts:", summary["Contexts"].sum())

print("Total proposed changes:", summary["ProposedChanges"].sum())

print("Total beneficial changes:", summary["BeneficialChanges"].sum())

print("Total harmful changes:", summary["HarmfulChanges"].sum())

print("Total skipped subfolds:", summary["SkippedSubfolds"].sum())

print("Total recorded runtime:", summary["RuntimeSeconds"].sum())

print("Current execution runtime:", time.perf_counter() - total_start)

print("\nCROSS-FITTED PROPOSALS COMPLETE")
