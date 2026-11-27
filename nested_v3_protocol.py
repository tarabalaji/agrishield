import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
OUTPUT = Path("results_v3/nested")

OUTPUT.mkdir(parents=True, exist_ok=True)

GROUPS = ["Region", "Year", "Scenario"]

dataset = pd.read_csv(DATA / "v3_development_features.csv")

assert len(dataset) == 5874

assert not dataset.isna().any().any()

assert not dataset.duplicated(GROUPS + ["IrrigationTarget"]).any()

# Assign stable identifiers.

dataset["RowID"] = np.arange(len(dataset))

dataset["ContextID"] = dataset.groupby(GROUPS).ngroup()

dataset["LocationYearID"] = dataset.groupby(["Region", "Year"]).ngroup()

# Separate original base training data
# from subsequent development data.

base_mask = (
    (dataset["Year"] <= 2015)
    & (dataset["Scenario"] == "historical")
    & (dataset["Source"] == "Original Historical")
)

base_data = dataset[base_mask].copy()

development = dataset[~base_mask].copy()

assert len(base_data) == 528
assert len(development) == 5346

assert base_data["ContextID"].nunique() == 48
assert development["ContextID"].nunique() == 486

YEARS = sorted(development["Year"].unique())

LOCATIONS = sorted(dataset["Region"].unique())

assert len(YEARS) == 10
assert len(LOCATIONS) == 9

folds = []
summaries = []


def verify_partition(base_train, adaptation_train, validation):

    base_ids = set(base_train["RowID"])
    adaptation_ids = set(adaptation_train["RowID"])
    validation_ids = set(validation["RowID"])

    assert base_ids.isdisjoint(adaptation_ids)

    assert base_ids.isdisjoint(validation_ids)

    assert adaptation_ids.isdisjoint(validation_ids)

    training_contexts = set(pd.concat([base_train, adaptation_train])["ContextID"])

    assert training_contexts.isdisjoint(validation["ContextID"])

    for partition in [base_train, adaptation_train, validation]:
        sizes = partition.groupby(GROUPS).size()

        assert (sizes == 11).all()


def register_fold(scheme, held_out, base_train, adaptation_train, validation):

    verify_partition(base_train, adaptation_train, validation)

    fold_id = f"{scheme}_{held_out}"

    folds.append(
        {
            "FoldID": fold_id,
            "Scheme": scheme,
            "HeldOut": str(held_out),
            "BaseTrainingRows": base_train["RowID"].tolist(),
            "AdaptationTrainingRows": adaptation_train["RowID"].tolist(),
            "ValidationRows": validation["RowID"].tolist(),
        }
    )

    summaries.append(
        {
            "FoldID": fold_id,
            "Scheme": scheme,
            "HeldOut": str(held_out),
            "BaseRows": len(base_train),
            "AdaptationRows": len(adaptation_train),
            "ValidationRows": len(validation),
            "BaseContexts": base_train["ContextID"].nunique(),
            "AdaptationContexts": adaptation_train["ContextID"].nunique(),
            "ValidationContexts": validation["ContextID"].nunique(),
            "ShiftedValidationContexts": validation.loc[
                validation["Scenario"] != "historical", "ContextID"
            ].nunique(),
            "HistoricalValidationContexts": validation.loc[
                validation["Scenario"] == "historical", "ContextID"
            ].nunique(),
        }
    )


# Temporal outer folds.

for year in YEARS:
    base_train = base_data.copy()

    adaptation_train = development[development["Year"] != year].copy()

    validation = development[development["Year"] == year].copy()

    assert year not in base_train["Year"].values

    assert year not in adaptation_train["Year"].values

    register_fold("temporal", year, base_train, adaptation_train, validation)


# Geographic outer folds.

for location in LOCATIONS:
    base_train = base_data[base_data["Region"] != location].copy()

    adaptation_train = development[development["Region"] != location].copy()

    validation = development[development["Region"] == location].copy()

    assert location not in base_train["Region"].values

    assert location not in adaptation_train["Region"].values

    register_fold("geographic", location, base_train, adaptation_train, validation)


# Verify complete validation coverage.

for scheme in ["temporal", "geographic"]:
    validation_ids = [
        row_id
        for fold in folds
        if fold["Scheme"] == scheme
        for row_id in fold["ValidationRows"]
    ]

    assert len(validation_ids) == len(development)

    assert len(set(validation_ids)) == len(development)

    assert set(validation_ids) == set(development["RowID"])


# Save protocol.

summary = pd.DataFrame(summaries)

dataset.to_csv(OUTPUT / "indexed_development_data.csv", index=False)

summary.to_csv(OUTPUT / "outer_fold_summary.csv", index=False)

with open(OUTPUT / "outer_folds.json", "w") as file:
    json.dump(folds, file, indent=4)

protocol = {
    "Version": "AgriShield V3",
    "Status": "Development validation",
    "PrimaryMetric": "Mean decision regret",
    "PrimaryCondition": "Climate Shift",
    "SecondaryMetrics": [
        "Maximum decision regret",
        "Mean crop yield",
        "Mean irrigation water",
        "Historical regret degradation",
        "Active repair count",
        "Intervention acceptance rate",
    ],
    "RepairBudget": 2,
    "CandidateGateThresholds": [
        0,
        0.00025,
        0.0005,
        0.001,
        0.002,
        0.003,
        0.005,
        0.0075,
        0.01,
        0.015,
    ],
    "GateSelectionObjective": "Shifted regret plus positive historical degradation",
    "WaterWeight": 0.5,
    "RandomSeed": 42,
    "TemporalOuterFolds": len(YEARS),
    "GeographicOuterFolds": len(LOCATIONS),
    "TotalOuterFolds": len(folds),
    "BaseTrainingContexts": 48,
    "DevelopmentContexts": 486,
    "IndependentHoldoutUsed": False,
}

with open(OUTPUT / "validation_protocol.json", "w") as file:
    json.dump(protocol, file, indent=4)


print("\nV3 NESTED VALIDATION PROTOCOL")

print("Total simulations:", len(dataset))

print("Base training simulations:", len(base_data))

print("Development simulations:", len(development))

print("Development contexts:", 486)

print("Temporal outer folds:", len(YEARS))

print("Geographic outer folds:", len(LOCATIONS))

print("Total outer folds:", len(folds))

print("\nTEMPORAL VALIDATION FOLDS\n")

print(summary[summary["Scheme"] == "temporal"].to_string(index=False))

print("\nGEOGRAPHIC VALIDATION FOLDS\n")

print(summary[summary["Scheme"] == "geographic"].to_string(index=False))

print("\nRow separation: PASSED")

print("Context separation: PASSED")

print("Complete validation coverage: PASSED")

print("Irrigation strategy grouping: PASSED")

print("\nNESTED VALIDATION PROTOCOL COMPLETE")
