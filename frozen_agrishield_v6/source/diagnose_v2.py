from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from adaptive_bcdr import (
    AdaptiveRepairConfiguration,
    configuration_name,
    generate_configurations,
)
from decision_evaluation import evaluate_decisions
from seasonal_models import MODULES

OUTPUT = Path("results_v3")
OUTPUT.mkdir(exist_ok=True)

FROZEN = Path("frozen_agrishield")
TEST = Path("independent_test_v2")

GROUPS = ["Region", "Year", "Scenario"]

TOLERANCE = 1e-10

decisions = pd.read_csv(TEST / "results/independent_decisions.csv")

selections = pd.read_csv(
    TEST / "results/adaptive_selections.csv", keep_default_na=False
)

data = pd.read_csv(TEST / "independent_seasonal_features.csv")

# Compare Adaptive BCDR with Static.

static = decisions[decisions["Method"] == "Static"].copy()

adaptive = decisions[decisions["Method"] == "Adaptive BCDR"].copy()

comparison = static.merge(
    adaptive, on=GROUPS, suffixes=("_Static", "_Adaptive"), validate="one_to_one"
)

comparison = comparison.merge(selections, on=GROUPS, how="left", validate="one_to_one")

comparison["RegretImprovement"] = (
    comparison["Regret_Static"] - comparison["Regret_Adaptive"]
)

comparison["WaterChange"] = (
    comparison["SelectedWater_Adaptive"] - comparison["SelectedWater_Static"]
)

comparison["YieldChange"] = (
    comparison["SelectedYield_Adaptive"] - comparison["SelectedYield_Static"]
)

comparison["TargetChange"] = (
    comparison["SelectedTarget_Adaptive"] - comparison["SelectedTarget_Static"]
)

comparison["Outcome"] = np.select(
    [
        comparison["RegretImprovement"] > TOLERANCE,
        comparison["RegretImprovement"] < -TOLERANCE,
    ],
    ["Improved", "Worsened"],
    default="Unchanged",
)

comparison.to_csv(OUTPUT / "v2_failure_analysis.csv", index=False)

failures = comparison[comparison["Outcome"] == "Worsened"].copy()

improvements = comparison[comparison["Outcome"] == "Improved"].copy()

display_columns = GROUPS + [
    "OptimalTarget_Static",
    "SelectedTarget_Static",
    "SelectedTarget_Adaptive",
    "Regret_Static",
    "Regret_Adaptive",
    "RegretImprovement",
    "WaterChange",
    "YieldChange",
]

print("\nWORSENED DECISIONS\n")

print(failures[display_columns].sort_values("RegretImprovement").to_string(index=False))

print("\nIMPROVED DECISIONS\n")

print(
    improvements[display_columns]
    .sort_values("RegretImprovement", ascending=False)
    .to_string(index=False)
)

# Analyze direction of decision errors.

comparison["AdaptiveTargetError"] = (
    comparison["SelectedTarget_Adaptive"] - comparison["OptimalTarget_Static"]
)

comparison["StaticTargetError"] = (
    comparison["SelectedTarget_Static"] - comparison["OptimalTarget_Static"]
)

print("\nTARGET ERROR ANALYSIS")

for method in ["Static", "Adaptive"]:
    errors = comparison[f"{method}TargetError"]

    print(f"\n{method}")

    print("Mean signed error:", errors.mean())

    print("Mean absolute error:", errors.abs().mean())

    print("Above optimal target:", (errors > 0).sum())
    print("Below optimal target:", (errors < 0).sum())
    print("Exact optimal target:", (errors == 0).sum())

# Evaluate every existing repair configuration.
# This is retrospective diagnostic analysis only.

repair_model = joblib.load(FROZEN / "repair_model.joblib")

configurations = generate_configurations(budget=2)

target_columns = [target for config in MODULES.values() for target in config["targets"]]


class BlindModel:
    def __init__(self, model):
        self.model = model

    def predict(self, inputs):

        inputs = inputs.drop(columns=target_columns, errors="ignore")

        return self.model.predict(inputs)


all_results = []

print("\nEVALUATING CANDIDATE REPAIRS")

for index, configuration in enumerate(configurations, start=1):
    model = AdaptiveRepairConfiguration(repair_model, configuration)

    result = evaluate_decisions(BlindModel(model), data, water_weight=0.5)

    result["Configuration"] = configuration_name(configuration)

    result["RepairCount"] = len(configuration)

    all_results.append(result)

    if index % 20 == 0:
        print(f"Evaluated {index}/{len(configurations)}")

candidate_results = pd.concat(all_results, ignore_index=True)

assert len(candidate_results) == 216 * 113

candidate_results.to_csv(OUTPUT / "v2_candidate_diagnostics.csv", index=False)

# Identify the best theoretically available
# configuration for each context.

oracle = (
    candidate_results.sort_values(["Regret", "RepairCount", "Configuration"])
    .drop_duplicates(GROUPS)
    .copy()
)

oracle = oracle.rename(
    columns={"Regret": "OracleRegret", "Configuration": "OracleConfiguration"}
)

diagnostic = comparison.merge(
    oracle[GROUPS + ["OracleRegret", "OracleConfiguration"]],
    on=GROUPS,
    validate="one_to_one",
)

diagnostic["SelectorGap"] = diagnostic["Regret_Adaptive"] - diagnostic["OracleRegret"]

diagnostic["AvailableImprovement"] = (
    diagnostic["Regret_Static"] - diagnostic["OracleRegret"]
)

assert diagnostic["SelectorGap"].ge(-TOLERANCE).all()

diagnostic.to_csv(OUTPUT / "v2_oracle_analysis.csv", index=False)

# Compare theoretical and actual performance.

diagnostic["Condition"] = np.where(
    diagnostic["Scenario"] == "historical", "Historical", "Climate Shift"
)

summary = (
    diagnostic.groupby("Condition")
    .agg(
        Contexts=("OracleRegret", "size"),
        StaticRegret=("Regret_Static", "mean"),
        AdaptiveRegret=("Regret_Adaptive", "mean"),
        OracleRegret=("OracleRegret", "mean"),
        SelectorGap=("SelectorGap", "mean"),
        AvailableImprovement=("AvailableImprovement", "mean"),
    )
    .reset_index()
)

summary["PotentialReductionPercent"] = (
    100 * summary["AvailableImprovement"] / summary["StaticRegret"].replace(0, np.nan)
)

summary.to_csv(OUTPUT / "v2_oracle_summary.csv", index=False)

print("\nORACLE DIAGNOSTIC SUMMARY\n")

print(summary.to_string(index=False))

print("\nBEST AVAILABLE CONFIGURATIONS\n")

print(oracle["OracleConfiguration"].value_counts().head(15))

shifted = diagnostic[diagnostic["Condition"] == "Climate Shift"]

print("\nCLIMATE-SHIFT DIAGNOSTICS")

print(
    "Contexts with available improvement:",
    (shifted["AvailableImprovement"] > TOLERANCE).sum(),
)

print(
    "Contexts with suboptimal repair selection:",
    (shifted["SelectorGap"] > TOLERANCE).sum(),
)

print(
    "Contexts with no achievable improvement:",
    (shifted["AvailableImprovement"] <= TOLERANCE).sum(),
)

print("\nDIAGNOSIS COMPLETE")
