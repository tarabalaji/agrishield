import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
OUTPUT = Path("results_v3")

OUTPUT.mkdir(exist_ok=True)

GROUPS = ["Region", "Year", "Scenario"]

YIELD_COLUMN = "Dry yield (tonne/ha)"
WATER_COLUMN = "Seasonal irrigation (mm)"

YIELD_REF = 15.0
WATER_REF = 1000.0
WATER_WEIGHT = 0.5

BASE_CLIMATE_FEATURES = [
    "MeanMinTemp",
    "MeanMaxTemp",
    "TotalPrecipitation",
    "TotalReferenceET",
    "HotDays",
    "DryDays",
    "MaxTemperature",
    "TemperatureVariability",
]

with open(OUTPUT / "temporal_feature_names.json") as file:
    TEMPORAL_FEATURES = json.load(file)

CLIMATE_FEATURES = BASE_CLIMATE_FEATURES + TEMPORAL_FEATURES + ["RegionCode"]

PAIR_FEATURES = CLIMATE_FEATURES + [
    "TargetA",
    "TargetB",
    "TargetDifference",
    "TargetMidpoint",
]


def calculate_utility(yield_value, water):

    return yield_value / YIELD_REF - WATER_WEIGHT * water / WATER_REF


def build_pairwise_dataset(dataset):

    records = []

    for keys, group in dataset.groupby(GROUPS):
        group = group.sort_values("IrrigationTarget").reset_index(drop=True)

        assert len(group) == 11

        assert group["IrrigationTarget"].nunique() == 11

        climate = group.iloc[0][CLIMATE_FEATURES].to_dict()

        metadata = dict(zip(GROUPS, keys))

        metadata["Source"] = group.iloc[0]["Source"]

        metadata["AgriculturalRegion"] = group.iloc[0]["AgriculturalRegion"]

        for i, j in combinations(range(11), 2):
            a = group.iloc[i]
            b = group.iloc[j]

            target_a = float(a["IrrigationTarget"])
            target_b = float(b["IrrigationTarget"])

            delta_yield = b[YIELD_COLUMN] - a[YIELD_COLUMN]

            delta_water = b[WATER_COLUMN] - a[WATER_COLUMN]

            utility_a = calculate_utility(a[YIELD_COLUMN], a[WATER_COLUMN])

            utility_b = calculate_utility(b[YIELD_COLUMN], b[WATER_COLUMN])

            delta_utility = utility_b - utility_a

            records.append(
                {
                    **metadata,
                    **climate,
                    "TargetA": target_a,
                    "TargetB": target_b,
                    "TargetDifference": target_b - target_a,
                    "TargetMidpoint": (target_a + target_b) / 2,
                    "DeltaYield": delta_yield,
                    "DeltaWater": delta_water,
                    "DeltaUtility": delta_utility,
                    "UtilityA": utility_a,
                    "UtilityB": utility_b,
                    "PreferB": int(delta_utility > 0),
                    "AdjacentTargets": int(target_b - target_a == 10),
                }
            )

    return pd.DataFrame(records)


if __name__ == "__main__":
    dataset = pd.read_csv(DATA / "v3_development_features.csv")

    assert len(dataset) == 5874

    pairs = build_pairwise_dataset(dataset)

    assert len(pairs) == 29370

    assert not pairs.isna().any().any()

    assert not pairs.duplicated(GROUPS + ["TargetA", "TargetB"]).any()

    assert np.isfinite(pairs.select_dtypes(include=[np.number]).to_numpy()).all()

    # Verify marginal utility calculations.

    reconstructed = (
        pairs["DeltaYield"] / YIELD_REF - WATER_WEIGHT * pairs["DeltaWater"] / WATER_REF
    )

    assert np.allclose(reconstructed, pairs["DeltaUtility"], atol=1e-10)

    # Verify pair counts.

    counts = pairs.groupby(GROUPS).size()

    assert (counts == 55).all()

    adjacent = pairs[pairs["AdjacentTargets"] == 1].copy()

    assert len(adjacent) == 5340

    critical = pairs[(pairs["TargetA"] == 30) & (pairs["TargetB"] == 40)].copy()

    assert len(critical) == 534

    # Save datasets.

    pairs.to_csv(DATA / "v3_marginal_dataset.csv", index=False)

    adjacent.to_csv(DATA / "v3_adjacent_pairs.csv", index=False)

    critical.to_csv(DATA / "v3_critical_pairs.csv", index=False)

    with open(OUTPUT / "marginal_feature_names.json", "w") as file:
        json.dump(PAIR_FEATURES, file, indent=4)

    print("\nMARGINAL DATASET SUMMARY")

    print("Total pairwise examples:", len(pairs))

    print("Unique contexts:", pairs.groupby(GROUPS).ngroups)

    print("Candidate input features:", len(PAIR_FEATURES))

    print("Adjacent target pairs:", len(adjacent))

    print("Critical 30-to-40 pairs:", len(critical))

    print("Missing values:", pairs.isna().sum().sum())

    print("\nPAIRWISE UTILITY DISTRIBUTION")

    for name, subset in [
        ("All pairs", pairs),
        ("Adjacent pairs", adjacent),
        ("30-to-40 pairs", critical),
    ]:
        delta = subset["DeltaUtility"]

        print(f"\n{name}")

        print("Mean utility change:", delta.mean())

        print("Standard deviation:", delta.std())

        print("Beneficial increases:", (delta > 1e-10).sum())

        print("Harmful increases:", (delta < -1e-10).sum())

        print("Equivalent decisions:", (delta.abs() <= 1e-10).sum())

    print("\n30-TO-40 TRANSITION BY SCENARIO")

    summary = critical.groupby("Scenario").agg(
        Contexts=("DeltaUtility", "size"),
        MeanYieldChange=("DeltaYield", "mean"),
        MeanWaterChange=("DeltaWater", "mean"),
        MeanUtilityChange=("DeltaUtility", "mean"),
        BeneficialRate=("PreferB", "mean"),
    )

    print(summary.to_string())

    summary.to_csv(OUTPUT / "critical_transition_summary.csv")

    print("\nMARGINAL DATASET COMPLETE")
