import time

import numpy as np
import pandas as pd

from bcdr import BCDR
from bcdr_selection import evaluate_configuration, select_modules
from seasonal_models import SeasonalAgriShield

data = pd.read_csv("data/shifted_seasonal_features.csv")

repair_data = data[data["Year"].between(2019, 2020)].copy()

selection_data = data[data["Year"] == 2021].copy()

base_model = SeasonalAgriShield()
base_model.load()

FRACTIONS = [0.25, 0.50, 0.75, 1.00]
N_TRIALS = 10

GROUP_COLUMNS = ["Region", "Year", "Scenario"]

groups = list(repair_data.groupby(GROUP_COLUMNS).groups.keys())

static_model = BCDR(base_model)

baseline = evaluate_configuration(static_model, [], selection_data)

baseline_regret = baseline["Regret"].mean()

records = []

for fraction in FRACTIONS:
    n_groups = max(1, round(len(groups) * fraction))

    trials = 1 if fraction == 1.0 else N_TRIALS

    for trial in range(trials):
        print(f"\nDATA FRACTION: {fraction:.0%} | TRIAL {trial + 1}/{trials}")

        rng = np.random.default_rng(42 + trial)

        indices = rng.permutation(len(groups))[:n_groups]

        selected_groups = pd.DataFrame(
            [groups[i] for i in indices], columns=GROUP_COLUMNS
        )

        subset = repair_data.merge(
            selected_groups, on=GROUP_COLUMNS, how="inner", validate="many_to_one"
        )

        bcdr = BCDR(base_model)

        start = time.perf_counter()

        bcdr.fit_repairs(subset)

        selected, _ = select_modules(bcdr, selection_data, budget=2, beta=0.5)

        adaptation_time = time.perf_counter() - start

        decisions = evaluate_configuration(bcdr, selected, selection_data)

        regret = decisions["Regret"].mean()

        records.append(
            {
                "DataFraction": fraction,
                "Trial": trial + 1,
                "TrainingGroups": n_groups,
                "TrainingSamples": len(subset),
                "SelectedModules": ", ".join(selected) or "None",
                "RepairCount": len(selected),
                "MeanRegret": regret,
                "MaxRegret": decisions["Regret"].max(),
                "MeanYield": decisions["SelectedYield"].mean(),
                "MeanWater": decisions["SelectedWater"].mean(),
                "MeanUtility": decisions["SelectedUtility"].mean(),
                "AdaptationTime": adaptation_time,
                "RegretReductionPercent": (1 - regret / baseline_regret) * 100,
            }
        )

results = pd.DataFrame(records)

summary = (
    results.groupby("DataFraction")
    .agg(
        TrainingSamples=("TrainingSamples", "mean"),
        Trials=("Trial", "count"),
        MeanRegret=("MeanRegret", "mean"),
        RegretStd=("MeanRegret", "std"),
        MeanYield=("MeanYield", "mean"),
        MeanWater=("MeanWater", "mean"),
        MeanUtility=("MeanUtility", "mean"),
        MeanAdaptationTime=("AdaptationTime", "mean"),
        MeanRegretReduction=("RegretReductionPercent", "mean"),
    )
    .reset_index()
)

print("\nDATA EFFICIENCY RESULTS\n")
print(summary.to_string(index=False))

results.to_csv("results/data_efficiency_trials.csv", index=False)

summary.to_csv("results/data_efficiency_summary.csv", index=False)
