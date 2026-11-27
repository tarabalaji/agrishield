from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT = Path("results_v3/nested")

decisions = pd.read_csv(OUTPUT / "outer_decisions.csv")

keys = ["Scheme", "Region", "Year", "Scenario"]

regret = decisions.pivot(index=keys, columns="Method", values="Regret").reset_index()

targets = decisions.pivot(
    index=keys, columns="Method", values="SelectedTarget"
).reset_index()

regret["Condition"] = np.where(
    regret["Scenario"] == "historical", "Historical", "Climate Shift"
)

regret["TwoCandidateOracle"] = regret[["Static", "Ungated Adaptive BCDR"]].min(axis=1)

regret["ExpandedCandidateOracle"] = regret[
    [
        "Static",
        "Ungated Adaptive BCDR",
        "Marginal-Only Ensemble",
        "Direct Utility HGB",
        "Direct Utility Ensemble",
    ]
].min(axis=1)

regret["GateSelectionGap"] = regret["Gated BCDR"] - regret["TwoCandidateOracle"]

regret["CandidateExpansionPotential"] = (
    regret["TwoCandidateOracle"] - regret["ExpandedCandidateOracle"]
)

regret["NeitherCandidateOptimal"] = regret["TwoCandidateOracle"] > 1e-10

regret["RepairBeatsMarginal"] = (
    regret["Ungated Adaptive BCDR"] < regret["Marginal-Only Ensemble"] - 1e-10
)

regret["MarginalBeatsRepair"] = (
    regret["Marginal-Only Ensemble"] < regret["Ungated Adaptive BCDR"] - 1e-10
)

regret["RepairBeatsDirectEnsemble"] = (
    regret["Ungated Adaptive BCDR"] < regret["Direct Utility Ensemble"] - 1e-10
)

regret["MarginalTargetOutsideCandidates"] = (
    targets["Marginal-Only Ensemble"] != targets["Static"]
) & (targets["Marginal-Only Ensemble"] != targets["Ungated Adaptive BCDR"])

assert (regret["GateSelectionGap"] >= -1e-10).all()

assert (regret["CandidateExpansionPotential"] >= -1e-10).all()

summary = regret.groupby(["Scheme", "Condition"]).agg(
    Contexts=("Static", "size"),
    Static=("Static", "mean"),
    Gated=("Gated BCDR", "mean"),
    Marginal=("Marginal-Only Ensemble", "mean"),
    Direct=("Direct Utility Ensemble", "mean"),
    TwoCandidateOracle=("TwoCandidateOracle", "mean"),
    ExpandedOracle=("ExpandedCandidateOracle", "mean"),
    GateSelectionGap=("GateSelectionGap", "mean"),
    ExpansionPotential=("CandidateExpansionPotential", "mean"),
    NeitherOptimal=("NeitherCandidateOptimal", "sum"),
    RepairBeatsMarginal=("RepairBeatsMarginal", "sum"),
    MarginalBeatsRepair=("MarginalBeatsRepair", "sum"),
    RepairBeatsDirect=("RepairBeatsDirectEnsemble", "sum"),
    MarginalOutsideCandidates=("MarginalTargetOutsideCandidates", "sum"),
)

regret.to_csv(OUTPUT / "v3_decision_space_diagnostics.csv", index=False)

summary.to_csv(OUTPUT / "v3_decision_space_summary.csv")

print("\nV3 DECISION-SPACE DIAGNOSIS\n")

for index, row in summary.iterrows():
    print(f"\n{index[0].upper()} — {index[1]}")

    print(row.to_string())

    print(
        "Potential regret reduction from candidate expansion:",
        round(
            100 * row["ExpansionPotential"] / max(row["TwoCandidateOracle"], 1e-12), 2
        ),
        "%",
    )

print("\nDIAGNOSIS COMPLETE")
