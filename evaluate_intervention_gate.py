from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT = Path("results_v3")

GROUPS = ["Region", "Year", "Scenario"]

TOLERANCE = 1e-10

THRESHOLDS = [0, 0.00025, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015]

# Load existing V2 decisions.

decisions = pd.read_csv(OUTPUT / "v2_failure_analysis.csv")

# Load out-of-fold marginal predictions.

predictions = pd.read_csv(OUTPUT / "marginal_oof_predictions.csv")

predictions = predictions[
    predictions["Model"].isin(["Random Forest", "HistGradientBoosting"])
].copy()

PAIR_KEYS = GROUPS + ["TargetA", "TargetB"]

predictions = predictions.pivot(
    index=PAIR_KEYS, columns="Model", values="PredictedDeltaUtility"
).reset_index()

predictions = predictions.rename(
    columns={"Random Forest": "RF", "HistGradientBoosting": "HGB"}
)

# Determine the direction of the proposed
# irrigation change.

decisions["TargetA"] = np.minimum(
    decisions["SelectedTarget_Static"], decisions["SelectedTarget_Adaptive"]
)

decisions["TargetB"] = np.maximum(
    decisions["SelectedTarget_Static"], decisions["SelectedTarget_Adaptive"]
)

decisions["Direction"] = np.sign(
    decisions["SelectedTarget_Adaptive"] - decisions["SelectedTarget_Static"]
)

decisions["ProposedChange"] = decisions["Direction"] != 0

# Match each proposed decision change
# to its marginal utility predictions.

decisions = decisions.merge(
    predictions, on=PAIR_KEYS, how="left", validate="one_to_one"
)

changed = decisions["ProposedChange"]

assert decisions.loc[changed, ["RF", "HGB"]].notna().all().all()

# No marginal prediction is needed when
# both methods select the same target.

decisions[["RF", "HGB"]] = decisions[["RF", "HGB"]].fillna(0)

# Convert predictions into utility gains
# relative to the Static decision.

decisions["RF_Gain"] = decisions["RF"] * decisions["Direction"]

decisions["HGB_Gain"] = decisions["HGB"] * decisions["Direction"]

decisions["Ensemble_Gain"] = np.minimum(decisions["RF_Gain"], decisions["HGB_Gain"])

decisions["ActualGain"] = decisions["Regret_Static"] - decisions["Regret_Adaptive"]

decisions["Condition"] = np.where(
    decisions["Scenario"] == "historical", "Historical", "Climate Shift"
)

# Inspect proposed decision changes.

print("\nPROPOSED DECISION CHANGES\n")

columns = GROUPS + [
    "SelectedTarget_Static",
    "SelectedTarget_Adaptive",
    "RF_Gain",
    "HGB_Gain",
    "Ensemble_Gain",
    "ActualGain",
]

print(decisions.loc[changed, columns].sort_values("ActualGain").to_string(index=False))

decisions.to_csv(OUTPUT / "v3_gate_diagnostics.csv", index=False)

# Evaluate intervention thresholds.

results = []
all_decisions = []

GATES = {"RF Gate": "RF_Gain", "HGB Gate": "HGB_Gain", "Ensemble Gate": "Ensemble_Gain"}

for gate_name, gain_column in GATES.items():
    for threshold in THRESHOLDS:
        accepted = decisions["ProposedChange"] & (decisions[gain_column] > threshold)

        evaluation = decisions.copy()

        evaluation["Gate"] = gate_name
        evaluation["Threshold"] = threshold
        evaluation["Accepted"] = accepted

        evaluation["GatedRegret"] = np.where(
            accepted, evaluation["Regret_Adaptive"], evaluation["Regret_Static"]
        )

        evaluation["GatedYield"] = np.where(
            accepted,
            evaluation["SelectedYield_Adaptive"],
            evaluation["SelectedYield_Static"],
        )

        evaluation["GatedWater"] = np.where(
            accepted,
            evaluation["SelectedWater_Adaptive"],
            evaluation["SelectedWater_Static"],
        )

        evaluation["GatedTarget"] = np.where(
            accepted,
            evaluation["SelectedTarget_Adaptive"],
            evaluation["SelectedTarget_Static"],
        )

        evaluation["Improvement"] = (
            evaluation["Regret_Static"] - evaluation["GatedRegret"]
        )

        for condition, subset in evaluation.groupby("Condition"):
            static_regret = subset["Regret_Static"].mean()

            adaptive_regret = subset["Regret_Adaptive"].mean()

            gated_regret = subset["GatedRegret"].mean()

            beneficial = subset["ActualGain"] > TOLERANCE

            harmful = subset["ActualGain"] < -TOLERANCE

            results.append(
                {
                    "Gate": gate_name,
                    "Threshold": threshold,
                    "Condition": condition,
                    "Contexts": len(subset),
                    "StaticRegret": static_regret,
                    "AdaptiveRegret": adaptive_regret,
                    "GatedRegret": gated_regret,
                    "MaxRegret": subset["GatedRegret"].max(),
                    "RegretReductionPercent": (
                        100 * (static_regret - gated_regret) / max(static_regret, 1e-12)
                    ),
                    "AcceptedChanges": subset["Accepted"].sum(),
                    "BeneficialAccepted": (subset["Accepted"] & beneficial).sum(),
                    "HarmfulAccepted": (subset["Accepted"] & harmful).sum(),
                    "BeneficialRejected": (~subset["Accepted"] & beneficial).sum(),
                    "HarmfulRejected": (~subset["Accepted"] & harmful).sum(),
                    "MeanYield": subset["GatedYield"].mean(),
                    "MeanWater": subset["GatedWater"].mean(),
                }
            )

        all_decisions.append(
            evaluation[
                GROUPS
                + [
                    "Gate",
                    "Threshold",
                    "Accepted",
                    "GatedRegret",
                    "GatedYield",
                    "GatedWater",
                    "GatedTarget",
                    "Improvement",
                ]
            ]
        )

summary = pd.DataFrame(results)

summary.to_csv(OUTPUT / "v3_gate_comparison.csv", index=False)

pd.concat(all_decisions, ignore_index=True).to_csv(
    OUTPUT / "v3_gate_decisions.csv", index=False
)

# Compare climate-shift performance.

display_columns = [
    "Gate",
    "Threshold",
    "GatedRegret",
    "MaxRegret",
    "RegretReductionPercent",
    "AcceptedChanges",
    "BeneficialAccepted",
    "HarmfulAccepted",
    "BeneficialRejected",
    "HarmfulRejected",
]

shifted = summary[summary["Condition"] == "Climate Shift"].sort_values("GatedRegret")

print("\nCLIMATE-SHIFT GATE PERFORMANCE\n")

print(shifted[display_columns].to_string(index=False))

historical = summary[summary["Condition"] == "Historical"].sort_values("GatedRegret")

print("\nHISTORICAL GATE PERFORMANCE\n")

print(historical[display_columns].to_string(index=False))

# Compare against Full Retraining.

original = pd.read_csv("independent_test_v2/results/independent_decisions.csv")

full_regret = original.loc[
    (original["Method"] == "Full Retraining") & (original["Scenario"] != "historical"),
    "Regret",
].mean()

print("\nFULL RETRAINING BENCHMARK:", full_regret)

print("\nTOP FIVE GATE CONFIGURATIONS\n")

print(shifted[display_columns].head(5).to_string(index=False))

print(
    "\nConfigurations outperforming Static:",
    (shifted["GatedRegret"] < shifted["StaticRegret"] - TOLERANCE).sum(),
)

print(
    "Configurations outperforming Full Retraining:",
    (shifted["GatedRegret"] < full_regret - TOLERANCE).sum(),
)

print("\nINTERVENTION GATE EVALUATION COMPLETE")
