import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from climate_shift import generate_shifted_weather
from simulator import calculate_et0, prepare_region_weather
from temporal_features import extract_temporal_features

DATA = Path("data")
TEST = Path("independent_test_v2")
OUTPUT = Path("results_v3")

OUTPUT.mkdir(exist_ok=True)

with open(TEST / "test_protocol.json") as file:
    protocol = json.load(file)

LOCATIONS = protocol["locations"]

GROUPS = ["Region", "Year", "Scenario"]

# Load all existing simulations.

historical = pd.read_csv(DATA / "seasonal_features.csv")

historical["Scenario"] = "historical"
historical["AgriculturalRegion"] = historical["Region"]
historical["Source"] = "Original Historical"

shifted = pd.read_csv(DATA / "shifted_seasonal_features.csv")

shifted["AgriculturalRegion"] = shifted["Region"]
shifted["Source"] = "Original Shifted"

expanded = pd.read_csv(DATA / "additional_development_standardized.csv")

expanded["AgriculturalRegion"] = expanded["Region"]
expanded["Source"] = "Expanded Development"

independent = pd.read_csv(TEST / "independent_seasonal_features.csv")

independent["Source"] = "Former V2 Holdout"

assert len(historical) == 858
assert len(shifted) == 1848
assert len(expanded) == 792
assert len(independent) == 2376

# Retain common modeling columns.

common_columns = [
    "Region",
    "AgriculturalRegion",
    "RegionCode",
    "Year",
    "Scenario",
    "IrrigationTarget",
    "MeanMinTemp",
    "MeanMaxTemp",
    "TotalPrecipitation",
    "TotalReferenceET",
    "HotDays",
    "DryDays",
    "MaxTemperature",
    "TemperatureVariability",
    "MeanSoilWater",
    "TotalActualET",
    "MeanWaterStress",
    "Dry yield (tonne/ha)",
    "Seasonal irrigation (mm)",
    "Source",
]

dataset = pd.concat(
    [
        historical[common_columns],
        shifted[common_columns],
        expanded[common_columns],
        independent[common_columns],
    ],
    ignore_index=True,
)

assert len(dataset) == 5874

assert not dataset.duplicated(GROUPS + ["IrrigationTarget"]).any()

assert not dataset.isna().any().any()

# Load weather for original and new locations.


def get_weather(location, scenario):

    if location not in LOCATIONS:
        if scenario == "historical":
            return prepare_region_weather(location)

        return generate_shifted_weather(location, scenario)

    config = LOCATIONS[location]

    weather = pd.read_csv(
        TEST / "weather" / f"{location}_weather.csv", parse_dates=["Date"]
    )

    weather = weather.sort_values("Date").reset_index(drop=True)

    weather["ReferenceET"] = calculate_et0(weather, config["latitude"])

    weather = weather[
        ["MinTemp", "MaxTemp", "Precipitation", "ReferenceET", "Date"]
    ].copy()

    if scenario == "historical":
        return weather

    with (
        patch("climate_shift.prepare_region_weather", return_value=weather.copy()),
        patch.dict(
            "climate_shift.REGION_LATITUDES", {config["region"]: config["latitude"]}
        ),
    ):
        return generate_shifted_weather(config["region"], scenario)


# Extract temporal features once per context.

contexts = dataset[GROUPS].drop_duplicates()

feature_records = []

weather_cache = {}

print("\nGENERATING TEMPORAL FEATURES")

for index, row in enumerate(contexts.itertuples(index=False), start=1):
    location = row.Region
    year = row.Year
    scenario = row.Scenario

    cache_key = (location, scenario)

    if cache_key not in weather_cache:
        weather_cache[cache_key] = get_weather(location, scenario)

    weather = weather_cache[cache_key]

    features = extract_temporal_features(weather, year)

    feature_records.append(
        {"Region": location, "Year": year, "Scenario": scenario, **features}
    )

    if index % 50 == 0:
        print(f"Completed {index}/{len(contexts)} contexts")

temporal = pd.DataFrame(feature_records)

assert len(temporal) == len(contexts)

assert not temporal.duplicated(GROUPS).any()

assert not temporal.isna().any().any()

TEMPORAL_FEATURES = [column for column in temporal.columns if column not in GROUPS]

assert len(TEMPORAL_FEATURES) == 59

# Merge temporal features into simulation dataset.

dataset = dataset.merge(temporal, on=GROUPS, how="left", validate="many_to_one")

# Verify dataset integrity.

assert len(dataset) == 5874

assert not dataset.isna().any().any()

numeric = dataset.select_dtypes(include=[np.number])

assert np.isfinite(numeric.to_numpy()).all()

context_sizes = dataset.groupby(GROUPS).size()

assert (context_sizes == 11).all()

# Verify that temporal features are identical
# across irrigation strategies in each context.

feature_variation = dataset.groupby(GROUPS)[TEMPORAL_FEATURES].nunique()

assert (feature_variation == 1).all().all()

# Save V3 development dataset.

dataset.to_csv(DATA / "v3_development_features.csv", index=False)

temporal.to_csv(DATA / "v3_temporal_contexts.csv", index=False)

with open(OUTPUT / "temporal_feature_names.json", "w") as file:
    json.dump(TEMPORAL_FEATURES, file, indent=4)

print("\nV3 DEVELOPMENT DATASET SUMMARY")

print("Dataset shape:", dataset.shape)

print("Total simulations:", len(dataset))

print("Unique decision contexts:", len(contexts))

print("Location-year groups:", dataset.groupby(["Region", "Year"]).ngroups)

print("Locations:", dataset["Region"].nunique())

print("Temporal features:", len(TEMPORAL_FEATURES))

print("Missing values:", dataset.isna().sum().sum())

print("\nSIMULATIONS BY SOURCE\n")

print(dataset["Source"].value_counts())

print("\nSIMULATIONS BY LOCATION\n")

print(dataset["Region"].value_counts())

print("\nSIMULATIONS BY SCENARIO\n")

print(dataset["Scenario"].value_counts())

print("\nDATASET INTEGRATION COMPLETE")
