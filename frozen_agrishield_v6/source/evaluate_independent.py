import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from adaptive_bcdr import AdaptiveRepairConfiguration
from adaptive_selector import AdaptiveContextModel
from decision_evaluation import evaluate_decisions
from seasonal_models import SeasonalAgriShield

FROZEN = Path("frozen_agrishield")
TEST_DIR = Path("independent_test")
RESULTS = TEST_DIR / "results"

RESULTS.mkdir(exist_ok=True)

# Verify frozen architecture.

with open(FROZEN / "manifest.json") as file:
    manifest = json.load(file)

for filename, expected_hash in manifest.items():
    actual_hash = hashlib.sha256((FROZEN / filename).read_bytes()).hexdigest()

    assert actual_hash == expected_hash, f"Frozen file modified: {filename}"

print("Frozen architecture integrity: PASSED")

# Load predetermined testing protocol.

with open(TEST_DIR / "test_protocol.json") as file:
    protocol = json.load(file)

BASELINES = protocol["baselines"]

WATER_WEIGHT = protocol["objective"]["water_weight"]

GROUP_COLUMNS = ["Region", "Year", "Scenario"]

# Load frozen models.

base_model = joblib.load(FROZEN / "base_model.joblib")

repair_model = joblib.load(FROZEN / "repair_model.joblib")

selector = joblib.load(FROZEN / "selector.joblib")

# Load independent dataset.

data = pd.read_csv(TEST_DIR / "independent_seasonal_features.csv")

data = data.sort_values(GROUP_COLUMNS + ["IrrigationTarget"]).reset_index(drop=True)

assert len(data) == 2376

assert not data.isna().any().any()

assert data.groupby(GROUP_COLUMNS).ngroups == 216

# Separate model inputs from simulator outcomes.

from seasonal_models import MODULES

target_columns = [target for config in MODULES.values() for target in config["targets"]]


class BlindPredictionModel:
    def __init__(self, model):
        self.model = model

    def predict(self, data):

        inputs = data.drop(columns=target_columns, errors="ignore")

        return self.model.predict(inputs)


def parse_configuration(configuration):

    if configuration == "None":
        return {}

    return {
        part.split(":")[0]: float(part.split(":")[1])
        for part in configuration.split("|")
    }


def evaluate_method(name, model, repair_count=None):

    start = time.perf_counter()

    decisions = evaluate_decisions(
        BlindPredictionModel(model), data, water_weight=WATER_WEIGHT
    )

    elapsed = time.perf_counter() - start

    decisions["Method"] = name

    if repair_count is not None:
        decisions["RepairCount"] = repair_count

    print(f"{name}: {len(decisions)} contexts | {elapsed:.3f}s")

    return decisions


all_results = []

# 1. Static baseline.

all_results.append(evaluate_method("Static", base_model, repair_count=0))

# 2. Random baseline.
# Evaluate all six possible pairs.

random_results = []

for configuration in BASELINES["Random"]:
    strengths = parse_configuration(configuration)

    model = AdaptiveRepairConfiguration(repair_model, strengths)

    decisions = evaluate_method("Random", model, repair_count=2)

    decisions["Configuration"] = configuration

    random_results.append(decisions)

random_details = pd.concat(random_results, ignore_index=True)

random_details.to_csv(RESULTS / "random_pair_decisions.csv", index=False)

# Expected performance under uniform
# random selection of two modules.

random_average = random_details.groupby(GROUP_COLUMNS, as_index=False).mean(
    numeric_only=True
)

random_average["Method"] = "Random"

all_results.append(random_average)

# 3–7. Predetermined selective repair baselines.

fixed_methods = [
    "Error-driven",
    "Greedy",
    "Global Binary BCDR",
    "Global Partial BCDR",
    "Soil Moisture Only",
]

for name in fixed_methods:
    strengths = parse_configuration(BASELINES[name])

    model = AdaptiveRepairConfiguration(repair_model, strengths)

    all_results.append(evaluate_method(name, model, repair_count=len(strengths)))

# 8. Full retraining baseline.
# Use development data only.

historical = pd.read_csv("data/seasonal_features.csv")

historical = historical[historical["Year"].between(2000, 2015)]

shifted = pd.read_csv("data/expanded_development_standardized.csv")

assert len(historical) == 528
assert len(shifted) == 1584

training_data = pd.concat([historical, shifted], ignore_index=True)

assert len(training_data) == 2112

hyperparameters = {
    module: {
        target: {
            key: value
            for key, value in model.get_params().items()
            if key != "random_state"
        }
        for target, model in models.items()
    }
    for module, models in base_model.models.items()
}

print("\nTRAINING FULL RETRAINING BASELINE")

print("Training samples:", len(training_data))

start = time.perf_counter()

full_model = SeasonalAgriShield(hyperparameters=hyperparameters)

full_model.train(training_data)

training_time = time.perf_counter() - start

print("Full retraining time:", round(training_time, 3), "seconds")

joblib.dump(full_model, RESULTS / "full_retraining_model.joblib")

all_results.append(evaluate_method("Full Retraining", full_model, repair_count=4))

# 9. Frozen Adaptive BCDR.

print("\nEVALUATING ADAPTIVE BCDR")

adaptive_model = AdaptiveContextModel(repair_model, selector)

adaptive_decisions = evaluate_method("Adaptive BCDR", adaptive_model)

selection_log = pd.DataFrame(adaptive_model.selection_log)

assert len(selection_log) == 216

assert not selection_log.duplicated(GROUP_COLUMNS).any()

assert selection_log["RepairCount"].between(0, 2).all()

selection_log.to_csv(RESULTS / "adaptive_selections.csv", index=False)

adaptive_decisions = adaptive_decisions.merge(
    selection_log[GROUP_COLUMNS + ["RepairCount"]],
    on=GROUP_COLUMNS,
    how="left",
    validate="one_to_one",
)

all_results.append(adaptive_decisions)

# Combine all evaluations.

decisions = pd.concat(all_results, ignore_index=True)

decisions["Condition"] = np.where(
    decisions["Scenario"] == "historical", "Historical", "Climate Shift"
)

decisions["AgriculturalRegion"] = decisions["Region"].map(
    {name: config["region"] for name, config in protocol["locations"].items()}
)

assert len(decisions) == 1944

assert decisions["Method"].nunique() == 9

assert not decisions.duplicated(["Method"] + GROUP_COLUMNS).any()

assert decisions["Regret"].ge(-1e-10).all()

assert (
    not decisions[["Regret", "SelectedYield", "SelectedWater", "RepairCount"]]
    .isna()
    .any()
    .any()
)

# Verify identical frozen configurations.

greedy = decisions[decisions["Method"] == "Greedy"].sort_values(GROUP_COLUMNS)

global_binary = decisions[decisions["Method"] == "Global Binary BCDR"].sort_values(
    GROUP_COLUMNS
)

assert np.allclose(greedy["Regret"], global_binary["Regret"])

# Save detailed results.

decisions.to_csv(RESULTS / "independent_decisions.csv", index=False)

# Aggregate performance.

summary = (
    decisions.groupby(["Condition", "Method"])
    .agg(
        Contexts=("Regret", "size"),
        MeanRegret=("Regret", "mean"),
        MaxRegret=("Regret", "max"),
        MeanYield=("SelectedYield", "mean"),
        MeanWater=("SelectedWater", "mean"),
        MeanUtility=("SelectedUtility", "mean"),
        MeanRepairCount=("RepairCount", "mean"),
    )
    .reset_index()
)

static_reference = summary[summary["Method"] == "Static"].set_index("Condition")[
    "MeanRegret"
]

summary["StaticRegret"] = summary["Condition"].map(static_reference)

summary["RegretReductionPercent"] = (
    100 * (summary["StaticRegret"] - summary["MeanRegret"]) / summary["StaticRegret"]
)

summary = summary.sort_values(["Condition", "MeanRegret"])

summary.to_csv(RESULTS / "independent_summary.csv", index=False)

# Scenario-level performance.

scenario_summary = (
    decisions.groupby(["Scenario", "Method"])
    .agg(
        MeanRegret=("Regret", "mean"),
        MaxRegret=("Regret", "max"),
        MeanYield=("SelectedYield", "mean"),
        MeanWater=("SelectedWater", "mean"),
        MeanUtility=("SelectedUtility", "mean"),
    )
    .reset_index()
)

scenario_summary.to_csv(RESULTS / "independent_scenarios.csv", index=False)

# Location-level performance.

location_summary = (
    decisions.groupby(["Condition", "Region", "Method"])
    .agg(
        MeanRegret=("Regret", "mean"),
        MeanYield=("SelectedYield", "mean"),
        MeanWater=("SelectedWater", "mean"),
    )
    .reset_index()
)

location_summary.to_csv(RESULTS / "independent_locations.csv", index=False)

# Regional performance.

regional_summary = (
    decisions.groupby(["Condition", "AgriculturalRegion", "Method"])
    .agg(
        MeanRegret=("Regret", "mean"),
        MeanYield=("SelectedYield", "mean"),
        MeanWater=("SelectedWater", "mean"),
    )
    .reset_index()
)

regional_summary.to_csv(RESULTS / "independent_regions.csv", index=False)

# Paired comparison against static.

paired = decisions.pivot(
    index=GROUP_COLUMNS, columns="Method", values="Regret"
).reset_index()

paired["Improvement"] = paired["Static"] - paired["Adaptive BCDR"]

paired.to_csv(RESULTS / "paired_regret.csv", index=False)

shifted_paired = paired[paired["Scenario"] != "historical"]

tolerance = 1e-10

improved = (shifted_paired["Improvement"] > tolerance).sum()

worsened = (shifted_paired["Improvement"] < -tolerance).sum()

unchanged = (shifted_paired["Improvement"].abs() <= tolerance).sum()

# Print final results.

print("\n" + "=" * 75)

print("INDEPENDENT CLIMATE-SHIFT PERFORMANCE")

print("=" * 75)

print(summary[summary["Condition"] == "Climate Shift"].to_string(index=False))

print("\n" + "=" * 75)

print("INDEPENDENT HISTORICAL PERFORMANCE")

print("=" * 75)

print(summary[summary["Condition"] == "Historical"].to_string(index=False))

print("\nSCENARIO REGRET COMPARISON")

print(
    scenario_summary.pivot(
        index="Scenario", columns="Method", values="MeanRegret"
    ).to_string()
)

print("\nADAPTIVE BCDR VS STATIC")

print("Improved contexts:", improved)
print("Worsened contexts:", worsened)
print("Unchanged contexts:", unchanged)

print("\nADAPTIVE REPAIR COUNT DISTRIBUTION")

print(selection_log["RepairCount"].value_counts().sort_index())

print("\nTotal decision evaluations:", len(decisions))

print("Independent evaluation complete.")

print("Results saved to:", RESULTS)
