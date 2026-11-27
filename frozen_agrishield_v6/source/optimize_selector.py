import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from adaptive_selector import AdaptiveSelector
from context_bcdr import CONTEXT_FEATURES, GROUP_COLUMNS

CACHE = Path("results_v2/nested_cache")
RESULTS = Path("results_v2")

YEARS = list(range(2016, 2022))

PARAMETER_GRID = {
    "bandwidth": [0.5, 1.0, 2.0, 4.0],
    "shrinkage": [0.0, 0.5, 1.0],
    "utility_weight": [0.0, 0.1, 0.25],
    "beta": [0.0, 0.5, 1.0],
    "complexity_penalty": [0.0, 0.01, 0.05],
    "region_penalty": [0.0, 1.0],
}

parameter_names = list(PARAMETER_GRID)

parameter_combinations = [
    dict(zip(parameter_names, values)) for values in product(*PARAMETER_GRID.values())
]

print("Hyperparameter combinations:", len(parameter_combinations))

records = []

for year in YEARS:
    print(f"\nEVALUATION YEAR: {year}")

    training = pd.read_csv(CACHE / f"inner_training_{year}.csv", keep_default_na=False)

    evaluation = pd.read_csv(
        CACHE / f"outer_evaluation_{year}.csv", keep_default_na=False
    )

    assert year not in training["Year"].values
    assert len(training) == 15255
    assert len(evaluation) == 3051

    selector = AdaptiveSelector(historical_protection=False)

    selector.fit(training)

    contexts = (
        evaluation[GROUP_COLUMNS + CONTEXT_FEATURES]
        .drop_duplicates(GROUP_COLUMNS)
        .reset_index(drop=True)
    )

    context_index = pd.MultiIndex.from_frame(contexts[GROUP_COLUMNS])

    configurations = selector.configurations

    def evaluation_matrix(column):

        return (
            evaluation.pivot(
                index=GROUP_COLUMNS, columns="Configuration", values=column
            )
            .reindex(index=context_index, columns=configurations)
            .to_numpy()
        )

    regret = evaluation_matrix("Regret")
    utility_error = evaluation_matrix("UtilityError")

    static_index = configurations.index("None")

    static_regret = regret[:, static_index]

    historical_mask = (contexts["Scenario"] == "historical").to_numpy()

    shifted_mask = ~historical_mask

    # Precompute context distances.

    from adaptive_selector import NUMERIC_FEATURES

    transformed = selector.scaler.transform(contexts[NUMERIC_FEATURES])

    distances = np.sum(
        (transformed[:, None, :] - selector.context_matrix[None, :, :]) ** 2, axis=2
    )

    region_mismatch = (
        contexts["RegionCode"].to_numpy()[:, None] != selector.regions[None, :]
    )

    n_clusters = len(selector.cluster_matrix)

    row_indices = np.arange(len(contexts))

    for index, params in enumerate(parameter_combinations, start=1):
        squared_distances = distances + params["region_penalty"] * region_mismatch

        log_weights = -squared_distances / (2 * params["bandwidth"] ** 2)

        log_weights -= log_weights.max(axis=1, keepdims=True)

        weights = np.exp(log_weights)

        weights /= weights.sum(axis=1, keepdims=True)

        weights = (1 - params["shrinkage"]) * weights + params[
            "shrinkage"
        ] / weights.shape[1]

        combined = (
            selector.normalized_regret
            + params["utility_weight"] * selector.normalized_utility
        )

        expected = weights @ combined

        expected_regret = weights @ selector.regret_matrix

        uncertainty = np.zeros_like(expected)

        for i in range(len(contexts)):
            deviations = combined - expected[i]

            weighted = weights[i, :, None] * deviations

            cluster_deviations = selector.cluster_matrix @ weighted

            uncertainty[i] = np.sqrt(
                n_clusters
                / max(n_clusters - 1, 1)
                * np.sum(cluster_deviations**2, axis=0)
            )

        scores = (
            expected
            - params["beta"] * uncertainty
            - params["complexity_penalty"] * selector.repair_counts
        )

        # Reject repairs with nonpositive
        # estimated regret improvement.

        scores[expected_regret <= 0] = -np.inf

        scores[:, static_index] = 0

        # Break ties using fewer modules
        # and lower repair strengths.

        selected = np.lexsort(
            (
                np.broadcast_to(selector.total_strengths, scores.shape),
                np.broadcast_to(selector.repair_counts, scores.shape),
                -scores,
            ),
            axis=1,
        )[:, 0]

        chosen_regret = regret[row_indices, selected]

        chosen_error = utility_error[row_indices, selected]

        improvement = static_regret - chosen_regret

        records.append(
            {
                **params,
                "Year": year,
                "ShiftedRegret": (chosen_regret[shifted_mask].mean()),
                "HistoricalRegret": (chosen_regret[historical_mask].mean()),
                "StaticShiftedRegret": (static_regret[shifted_mask].mean()),
                "StaticHistoricalRegret": (static_regret[historical_mask].mean()),
                "ShiftedUtilityError": (chosen_error[shifted_mask].mean()),
                "MaxShiftedRegret": (chosen_regret[shifted_mask].max()),
                "ShiftedAbstentionRate": (
                    selected[shifted_mask] == static_index
                ).mean(),
                "HistoricalAbstentionRate": (
                    selected[historical_mask] == static_index
                ).mean(),
                "MeanRepairCount": (selector.repair_counts[selected].mean()),
                "PositiveCases": (improvement[shifted_mask] > 1e-10).sum(),
                "NegativeCases": (improvement[shifted_mask] < -1e-10).sum(),
            }
        )

        if index % 100 == 0:
            print(f"Evaluated {index}/{len(parameter_combinations)}")

    print(f"Completed year {year}")


fold_results = pd.DataFrame(records)

summary = fold_results.groupby(parameter_names, as_index=False).agg(
    ShiftedRegret=("ShiftedRegret", "mean"),
    HistoricalRegret=("HistoricalRegret", "mean"),
    StaticShiftedRegret=("StaticShiftedRegret", "mean"),
    StaticHistoricalRegret=("StaticHistoricalRegret", "mean"),
    ShiftedUtilityError=("ShiftedUtilityError", "mean"),
    MaxShiftedRegret=("MaxShiftedRegret", "max"),
    ShiftedAbstentionRate=("ShiftedAbstentionRate", "mean"),
    HistoricalAbstentionRate=("HistoricalAbstentionRate", "mean"),
    MeanRepairCount=("MeanRepairCount", "mean"),
    PositiveCases=("PositiveCases", "sum"),
    NegativeCases=("NegativeCases", "sum"),
)

summary["ShiftedRegretReduction"] = (
    100
    * (summary["StaticShiftedRegret"] - summary["ShiftedRegret"])
    / summary["StaticShiftedRegret"]
)

summary["HistoricalRegretChange"] = (
    100
    * (summary["HistoricalRegret"] - summary["StaticHistoricalRegret"])
    / summary["StaticHistoricalRegret"]
)

# Penalize historical deterioration.

summary["Objective"] = summary["ShiftedRegret"] + np.maximum(
    summary["HistoricalRegret"] - summary["StaticHistoricalRegret"], 0
)

summary = summary.sort_values(
    ["Objective", "MaxShiftedRegret", "MeanRepairCount"]
).reset_index(drop=True)

fold_results.to_csv(RESULTS / "selector_optimization_folds.csv", index=False)

summary.to_csv(RESULTS / "selector_optimization_summary.csv", index=False)

best = summary.iloc[0]

best_parameters = {name: float(best[name]) for name in parameter_names}

best_parameters["historical_protection"] = False

with open(RESULTS / "best_selector_parameters.json", "w") as file:
    json.dump(best_parameters, file, indent=4)

print("\nTOP 15 SELECTOR CONFIGURATIONS\n")

print(summary.head(15).to_string(index=False))

print("\nBEST PARAMETERS\n")

print(json.dumps(best_parameters, indent=4))

print("\nBEST PERFORMANCE\n")

print(best.to_string())

print("\nTotal hyperparameter-fold evaluations:", len(fold_results))

print("\nSELECTOR OPTIMIZATION COMPLETE")
