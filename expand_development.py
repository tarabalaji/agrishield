from pathlib import Path

import numpy as np
import pandas as pd

from seasonal_features import extract_weather_features
from simulator import (
    REGION_LATITUDES,
    calculate_et0,
    prepare_region_weather,
    simulate_maize,
)

DATA_DIR = Path("data")

REGIONS = {"california": 0, "nebraska": 1, "texas": 2}

YEARS = range(2016, 2019)

TARGETS = range(0, 101, 10)

SCENARIOS = [
    "moderate_warming",
    "severe_warming",
    "drought",
    "compound_shift",
    "extreme_heatwave",
    "prolonged_dry_spell",
    "rainfall_redistribution",
    "compound_extreme",
]


def apply_shift(weather, region, year, scenario):

    df = weather.copy()

    dates = df["Date"]

    season = (dates.dt.year == year) & (dates.dt.month >= 4) & (dates.dt.month <= 9)

    heatwave = (dates >= pd.Timestamp(f"{year}-07-10")) & (
        dates <= pd.Timestamp(f"{year}-07-23")
    )

    dry_spell = (dates >= pd.Timestamp(f"{year}-07-01")) & (
        dates <= pd.Timestamp(f"{year}-07-30")
    )

    temp_columns = ["MinTemp", "MaxTemp"]

    if scenario == "moderate_warming":
        df.loc[season, temp_columns] += 2

    elif scenario == "severe_warming":
        df.loc[season, temp_columns] += 4

    elif scenario == "drought":
        df.loc[season, "Precipitation"] *= 0.7

    elif scenario == "compound_shift":
        df.loc[season, temp_columns] += 4
        df.loc[season, "Precipitation"] *= 0.7

    elif scenario == "extreme_heatwave":
        df.loc[heatwave, temp_columns] += 7

    elif scenario == "prolonged_dry_spell":
        df.loc[dry_spell, "Precipitation"] = 0

    elif scenario == "rainfall_redistribution":
        rainy_days = df.index[season & (df["Precipitation"] > 0)]

        original_total = df.loc[season, "Precipitation"].sum()

        if len(rainy_days) > 1:
            df.loc[rainy_days[::2], "Precipitation"] = 0

            remaining_total = df.loc[season, "Precipitation"].sum()

            if remaining_total > 0:
                df.loc[season, "Precipitation"] *= original_total / remaining_total

    elif scenario == "compound_extreme":
        df.loc[season, temp_columns] += 3
        df.loc[season, "Precipitation"] *= 0.7

        df.loc[heatwave, temp_columns] += 7
        df.loc[dry_spell, "Precipitation"] = 0

    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    df["ReferenceET"] = calculate_et0(df, REGION_LATITUDES[region])

    return df


records = []

total = len(REGIONS) * len(YEARS) * len(SCENARIOS) * len(TARGETS)

completed = 0

for region, region_code in REGIONS.items():
    weather = prepare_region_weather(region)

    for year in YEARS:
        for scenario in SCENARIOS:
            shifted_weather = apply_shift(weather, region, year, scenario)

            features = extract_weather_features(region, year, weather=shifted_weather)

            for target in TARGETS:
                result = simulate_maize(region, year, target, weather=shifted_weather)

                seasonal = result["seasonal"].iloc[0]

                flux = result["water_flux"]

                flux = flux[(flux["dap"] > 0) & (flux["season_counter"] == 0)].copy()

                actual_et = flux["Es"] + flux["Tr"]

                valid_stress = flux["TrPot"] > 1e-6

                stress = np.clip(
                    1
                    - (flux.loc[valid_stress, "Tr"] / flux.loc[valid_stress, "TrPot"]),
                    0,
                    1,
                )

                record = {
                    "SimulationID": (f"{region}_{year}_{scenario}_{target}"),
                    "Region": region,
                    "RegionCode": region_code,
                    "Year": year,
                    "Scenario": scenario,
                    "IrrigationTarget": target,
                    "MeanSoilWater": flux["Wr"].mean(),
                    "TotalActualET": actual_et.sum(),
                    "MeanWaterStress": stress.mean(),
                    "Dry yield (tonne/ha)": seasonal["Dry yield (tonne/ha)"],
                    "Seasonal irrigation (mm)": seasonal["Seasonal irrigation (mm)"],
                }

                record.update(features)

                records.append(record)

                completed += 1

                if completed % 25 == 0:
                    print(f"Completed {completed}/{total}")


new_data = pd.DataFrame(records)

assert len(new_data) == 792

existing = pd.read_csv(DATA_DIR / "shifted_seasonal_features.csv")

existing_development = existing[existing["Year"].between(2019, 2021)].copy()

expanded = pd.concat([existing_development, new_data], ignore_index=True)

assert len(expanded) == 1584

assert not expanded.duplicated(["Region", "Year", "Scenario", "IrrigationTarget"]).any()

assert expanded["Year"].max() == 2021

expanded = expanded.sort_values(
    ["Region", "Year", "Scenario", "IrrigationTarget"]
).reset_index(drop=True)

new_data.to_csv(DATA_DIR / "additional_development.csv", index=False)

expanded.to_csv(DATA_DIR / "expanded_development.csv", index=False)

print("\nEXPANDED DEVELOPMENT DATASET")

print("Shape:", expanded.shape)

print("\nSimulations per year:")

print(expanded["Year"].value_counts().sort_index())

print("\nSimulations per scenario:")

print(expanded["Scenario"].value_counts())

print("\nMissing values by column:")

print(expanded.isna().sum())

print(
    "\nUnderlying region-year groups:",
    len(expanded[["Region", "Year"]].drop_duplicates()),
)

print("\nDEVELOPMENT EXPANSION COMPLETE")
