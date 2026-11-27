import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from climate_shift import generate_shifted_weather
from seasonal_features import extract_weather_features
from simulator import calculate_et0, simulate_maize

TEST_DIR = Path("independent_test")
WEATHER_DIR = TEST_DIR / "weather"
CACHE_DIR = TEST_DIR / "simulation_cache"

CACHE_DIR.mkdir(exist_ok=True)

with open(TEST_DIR / "test_protocol.json") as file:
    protocol = json.load(file)

LOCATIONS = protocol["locations"]
YEARS = protocol["years"]
SCENARIOS = list(protocol["scenarios"])
TARGETS = protocol["irrigation_targets"]

EXPECTED_TOTAL = len(LOCATIONS) * len(YEARS) * len(SCENARIOS) * len(TARGETS)

YIELD_COL = "Dry yield (tonne/ha)"
WATER_COL = "Seasonal irrigation (mm)"


def prepare_weather(location):

    df = pd.read_csv(WEATHER_DIR / f"{location}_weather.csv", parse_dates=["Date"])

    df = df.sort_values("Date").reset_index(drop=True)

    df["ReferenceET"] = calculate_et0(df, LOCATIONS[location]["latitude"])

    return df[["MinTemp", "MaxTemp", "Precipitation", "ReferenceET", "Date"]].copy()


def get_shifted_weather(location, scenario):

    weather = prepare_weather(location)

    if scenario == "historical":
        return weather

    region = LOCATIONS[location]["region"]

    latitude = LOCATIONS[location]["latitude"]

    # Reuse the original climate perturbation
    # implementation with independent weather.

    with (
        patch("climate_shift.prepare_region_weather", return_value=weather.copy()),
        patch.dict("climate_shift.REGION_LATITUDES", {region: latitude}),
    ):
        shifted = generate_shifted_weather(region, scenario)

    return shifted


def extract_simulation_results(location, year, scenario, target, weather, features):

    region = LOCATIONS[location]["region"]

    simulation = simulate_maize(region, year, target, weather=weather)

    seasonal = simulation["seasonal"]

    assert len(seasonal) == 1

    seasonal = seasonal.iloc[0]

    flux = simulation["water_flux"]

    flux = flux[(flux["dap"] > 0) & (flux["season_counter"] == 0)].copy()

    assert len(flux) > 0

    flux["ActualET"] = flux["Es"] + flux["Tr"]

    flux["WaterStress"] = np.where(
        flux["TrPot"] > 1e-6, np.clip(1 - flux["Tr"] / flux["TrPot"], 0, 1), np.nan
    )

    record = {
        "SimulationID": (f"{location}_{year}_{scenario}_{target}"),
        # Region serves as the unique grouping key.
        "Region": location,
        # Preserve the original geographic encoding.
        "AgriculturalRegion": region,
        "RegionCode": LOCATIONS[location]["region_code"],
        "Year": year,
        "Scenario": scenario,
        "IrrigationTarget": target,
        **features,
        "MeanSoilWater": flux["Wr"].mean(),
        "TotalActualET": flux["ActualET"].sum(),
        "MeanWaterStress": flux["WaterStress"].mean(),
        YIELD_COL: seasonal[YIELD_COL],
        WATER_COL: seasonal[WATER_COL],
        "Split": "independent_test",
    }

    return record


all_results = []

completed = 0

for location in LOCATIONS:
    print(f"\nLOCATION: {location.upper()}")

    for scenario in SCENARIOS:
        print(f"\nScenario: {scenario}")

        cache_path = CACHE_DIR / (f"{location}_{scenario}.csv")

        expected_rows = len(YEARS) * len(TARGETS)

        if cache_path.exists():
            cached = pd.read_csv(cache_path)

            assert len(cached) == expected_rows

            assert not cached.isna().any().any()

            assert set(cached["Region"]) == {location}

            assert set(cached["Scenario"]) == {scenario}

            all_results.append(cached)

            completed += len(cached)

            print(f"Loaded cache: {completed}/{EXPECTED_TOTAL}")

            continue

        weather = get_shifted_weather(location, scenario)

        records = []

        for year in YEARS:
            features = extract_weather_features(
                LOCATIONS[location]["region"], year, weather=weather
            )

            for target in TARGETS:
                record = extract_simulation_results(
                    location, year, scenario, target, weather, features
                )

                records.append(record)

                completed += 1

            print(f"Completed {year}: {completed}/{EXPECTED_TOTAL}")

        batch = pd.DataFrame(records)

        assert len(batch) == expected_rows

        assert not batch.isna().any().any()

        batch.to_csv(cache_path, index=False)

        all_results.append(batch)


dataset = pd.concat(all_results, ignore_index=True)

# Dataset integrity checks.

assert len(dataset) == EXPECTED_TOTAL

assert dataset["SimulationID"].is_unique

assert not dataset.isna().any().any()

assert (dataset[YIELD_COL] >= 0).all()

assert (dataset[WATER_COL] >= 0).all()

assert (dataset["MeanSoilWater"] >= 0).all()

assert (dataset["TotalActualET"] >= 0).all()

assert dataset["MeanWaterStress"].between(0, 1).all()

context_sizes = dataset.groupby(["Region", "Year", "Scenario"]).size()

assert (context_sizes == len(TARGETS)).all()

assert len(context_sizes) == 216

assert set(dataset["Region"]) == set(LOCATIONS)

assert set(dataset["Year"]) == set(YEARS)

assert set(dataset["Scenario"]) == set(SCENARIOS)

output = TEST_DIR / "independent_seasonal_features.csv"

dataset.to_csv(output, index=False)

print("\nINDEPENDENT DATASET SUMMARY")

print("Dataset shape:", dataset.shape)

print("Total simulations:", len(dataset))

print("Decision contexts:", len(context_sizes))

print("Location-year groups:", dataset.groupby(["Region", "Year"]).ngroups)

print("Missing values:", dataset.isna().sum().sum())

print("\nSimulations per location:")

print(dataset["Region"].value_counts())

print("\nSimulations per scenario:")

print(dataset["Scenario"].value_counts())

print("\nSimulations per year:")

print(dataset["Year"].value_counts())

print("\nHistorical simulations:")

print((dataset["Scenario"] == "historical").sum())

print("\nClimate-shift simulations:")

print((dataset["Scenario"] != "historical").sum())

print("\nSaved:", output)

print("\nINDEPENDENT SIMULATIONS COMPLETE")
