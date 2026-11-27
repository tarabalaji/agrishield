import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from climate_shift import generate_shifted_weather
from seasonal_features import extract_weather_features
from simulator import calculate_et0, simulate_maize
from temporal_features import extract_temporal_features

ROOT = Path("frozen_agrishield_v6")
BASELINES = Path("frozen_v6_baselines")

TEST_DIR = Path("independent_test_v6")
WEATHER_DIR = TEST_DIR / "weather"
CACHE_DIR = TEST_DIR / "simulation_cache"

CACHE_DIR.mkdir(parents=True, exist_ok=True)

YIELD_COL = "Dry yield (tonne/ha)"
WATER_COL = "Seasonal irrigation (mm)"

OUTCOME_COLUMNS = [
    "MeanSoilWater",
    "TotalActualET",
    "MeanWaterStress",
    YIELD_COL,
    WATER_COL,
]

GROUPS = ["Region", "Year", "Scenario"]


def sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)

    return digest.hexdigest()


def verify_manifest(directory):

    with open(directory / "manifest.json") as file:
        manifest = json.load(file)

    for filename, metadata in manifest["Artifacts"].items():
        path = directory / filename

        assert path.exists(), filename

        assert sha256(path) == metadata["SHA256"], f"Frozen artifact changed: {path}"

    print(f"{directory.name}: {len(manifest['Artifacts'])} artifacts verified")

    return manifest


def verify_live_sources():

    source_files = [
        "climate_shift.py",
        "seasonal_features.py",
        "temporal_features.py",
        "simulator.py",
    ]

    for filename in source_files:
        live = Path(filename)

        frozen = ROOT / "source" / filename

        assert live.exists(), live

        assert frozen.exists(), frozen

        assert sha256(live) == sha256(frozen), (
            f"Live source differs from frozen source: {filename}"
        )

    print("Simulation source integrity: PASSED")


with open(ROOT / "independent_protocol.json") as file:
    protocol = json.load(file)

LOCATIONS = protocol["IndependentLocations"]
YEARS = protocol["Years"]
SCENARIOS = list(protocol["Scenarios"])
TARGETS = protocol["IrrigationTargets"]

EXPECTED_TOTAL = len(LOCATIONS) * len(YEARS) * len(SCENARIOS) * len(TARGETS)

EXPECTED_CONTEXTS = len(LOCATIONS) * len(YEARS) * len(SCENARIOS)

assert EXPECTED_TOTAL == 2376

assert EXPECTED_CONTEXTS == 216

assert len(LOCATIONS) == 6

assert len(YEARS) == 4

assert len(SCENARIOS) == 9

assert TARGETS == list(range(0, 101, 10))


def verify_weather():

    with open(TEST_DIR / "weather_collection_metadata.json") as file:
        metadata = json.load(file)

    assert metadata["MissingValues"] == 0

    assert metadata["IdenticalWeatherPairs"] == 0

    assert metadata["TotalWeatherRows"] == 8766

    assert metadata["V6ManifestSHA256"] == sha256(ROOT / "manifest.json")

    assert metadata["BaselineManifestSHA256"] == sha256(BASELINES / "manifest.json")

    weather_hashes = {}

    for location in LOCATIONS:
        path = WEATHER_DIR / f"{location}_weather.csv"

        with open(WEATHER_DIR / f"{location}_metadata.json") as file:
            site_metadata = json.load(file)

        actual_hash = sha256(path)

        assert actual_hash == site_metadata["SHA256"]

        weather_hashes[location] = actual_hash

    print("Independent weather integrity: PASSED")

    return weather_hashes


def prepare_weather(location):

    df = pd.read_csv(WEATHER_DIR / f"{location}_weather.csv", parse_dates=["Date"])

    df = df.sort_values("Date").reset_index(drop=True)

    assert len(df) == 1461

    assert not df.isna().any().any()

    df["ReferenceET"] = calculate_et0(df, LOCATIONS[location]["latitude"])

    return df[["MinTemp", "MaxTemp", "Precipitation", "ReferenceET", "Date"]].copy()


def get_shifted_weather(location, scenario):

    weather = prepare_weather(location)

    if scenario == "historical":
        return weather

    region = LOCATIONS[location]["region"]

    latitude = LOCATIONS[location]["latitude"]

    with (
        patch("climate_shift.prepare_region_weather", return_value=weather.copy()),
        patch.dict("climate_shift.REGION_LATITUDES", {region: latitude}),
    ):
        shifted = generate_shifted_weather(region, scenario)

    assert len(shifted) == len(weather)

    assert not shifted.isna().any().any()

    return shifted


def extract_all_features(location, year, weather):

    region = LOCATIONS[location]["region"]

    standard_features = extract_weather_features(region, year, weather=weather)

    temporal_features = extract_temporal_features(weather, year)

    assert len(standard_features) == 8, (
        f"Expected 8 standard weather features, received {len(standard_features)}"
    )

    assert len(temporal_features) == 59, (
        f"Expected 59 temporal features, received {len(temporal_features)}"
    )

    assert not (set(standard_features) & set(temporal_features))

    features = {**standard_features, **temporal_features}

    assert len(features) == 67

    assert np.isfinite(np.asarray(list(features.values()), dtype=float)).all()

    return features


def extract_simulation_results(location, year, scenario, target, weather, features):

    region = LOCATIONS[location]["region"]

    simulation = simulate_maize(region, year, target, weather=weather.copy())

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
        "Region": location,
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
        "Split": "independent_test_v6",
    }

    return record


def verify_batch(batch, location, scenario):

    expected_rows = len(YEARS) * len(TARGETS)

    assert len(batch) == expected_rows

    assert batch["SimulationID"].is_unique

    assert not batch.isna().any().any()

    assert set(batch["Region"]) == {location}

    assert set(batch["Scenario"]) == {scenario}

    assert set(batch["Year"]) == set(YEARS)

    assert set(batch["AgriculturalRegion"]) == {LOCATIONS[location]["region"]}

    assert set(batch["RegionCode"]) == {LOCATIONS[location]["region_code"]}

    for year, group in batch.groupby("Year"):
        assert sorted(group["IrrigationTarget"].tolist()) == sorted(TARGETS)

    numeric = batch.select_dtypes(include=[np.number])

    assert np.isfinite(numeric.to_numpy()).all()

    assert (batch[YIELD_COL] >= 0).all()

    assert (batch[WATER_COL] >= 0).all()

    assert (batch["MeanSoilWater"] >= 0).all()

    assert (batch["TotalActualET"] >= 0).all()

    assert batch["MeanWaterStress"].between(0, 1).all()


def verify_feature_schema(dataset):

    with open(ROOT / "configuration.json") as file:
        configuration = json.load(file)

    with open(ROOT / "development_evidence" / "temporal_feature_names.json") as file:
        temporal_names = json.load(file)

    # Support either a list or a dictionary
    # containing the temporal feature names.

    if isinstance(temporal_names, dict):
        candidates = [
            value
            for value in temporal_names.values()
            if isinstance(value, list) and len(value) == 59
        ]

        assert len(candidates) == 1

        temporal_names = candidates[0]

    assert len(temporal_names) == 59

    missing_temporal = set(temporal_names) - set(dataset.columns)

    assert not missing_temporal, f"Missing temporal features: {missing_temporal}"

    standard_names = [
        "MeanMinTemp",
        "MeanMaxTemp",
        "TotalPrecipitation",
        "TotalReferenceET",
        "HotDays",
        "DryDays",
        "MaxTemperature",
        "TemperatureVariability",
    ]

    required = standard_names + temporal_names + ["RegionCode", "IrrigationTarget"]

    assert len(required) == 69

    assert len(set(required)) == 69

    missing = set(required) - set(dataset.columns)

    assert not missing, f"Missing model inputs: {missing}"

    assert np.isfinite(dataset[required].to_numpy(dtype=float)).all()

    # Climate features must remain constant across
    # all irrigation candidates in a context.

    climate_features = standard_names + temporal_names + ["RegionCode"]

    variation = dataset.groupby(GROUPS)[climate_features].nunique()

    assert (variation == 1).all().all()

    print("Standard model inputs: 10")

    print("Temporal model inputs: 69")

    print("Climate context features: 68")

    print("Feature schema verification: PASSED")

    return required


def main():

    start = time.perf_counter()

    print("\nAGRISHIELD V6 INDEPENDENT SIMULATION GENERATION")

    verify_manifest(ROOT)

    baseline_manifest = verify_manifest(BASELINES)

    assert baseline_manifest["V6ManifestSHA256"] == (sha256(ROOT / "manifest.json"))

    verify_live_sources()

    weather_hashes = verify_weather()

    cache_protocol = {
        "Version": "V6",
        "V6ManifestSHA256": sha256(ROOT / "manifest.json"),
        "BaselineManifestSHA256": sha256(BASELINES / "manifest.json"),
        "IndependentProtocolSHA256": sha256(ROOT / "independent_protocol.json"),
        "SimulationScriptSHA256": sha256(Path(__file__)),
        "WeatherHashes": weather_hashes,
    }

    cache_protocol_path = CACHE_DIR / "cache_protocol.json"

    if cache_protocol_path.exists():
        with open(cache_protocol_path) as file:
            previous_protocol = json.load(file)

        assert previous_protocol == cache_protocol, (
            "Existing simulation cache belongs to a "
            "different script, protocol, or weather dataset."
        )

    else:
        assert not list(CACHE_DIR.glob("*.csv")), (
            "Unverified simulation cache detected."
        )

        with open(cache_protocol_path, "w") as file:
            json.dump(cache_protocol, file, indent=2)

    all_results = []

    completed = 0

    new_simulations = 0

    cached_simulations = 0

    print("\nSIMULATION PROTOCOL")

    print("Locations:", len(LOCATIONS))

    print("Years:", YEARS)

    print("Scenarios:", len(SCENARIOS))

    print("Irrigation targets:", TARGETS)

    print("Expected contexts:", EXPECTED_CONTEXTS)

    print("Expected simulations:", EXPECTED_TOTAL)

    for location in LOCATIONS:
        print(f"\nLOCATION: {location.upper()}")

        for scenario in SCENARIOS:
            print(f"\nScenario: {scenario}")

            cache_path = CACHE_DIR / (f"{location}_{scenario}.csv")

            cache_hash_path = CACHE_DIR / (f"{location}_{scenario}.sha256")

            if cache_path.exists() and cache_hash_path.exists():
                assert sha256(cache_path) == (cache_hash_path.read_text().strip())

                cached = pd.read_csv(cache_path)

                verify_batch(cached, location, scenario)

                all_results.append(cached)

                completed += len(cached)

                cached_simulations += len(cached)

                print(f"Loaded cache: {completed}/{EXPECTED_TOTAL}")

                continue

            weather = get_shifted_weather(location, scenario)

            records = []

            for year in YEARS:
                features = extract_all_features(location, year, weather)

                for target in TARGETS:
                    record = extract_simulation_results(
                        location, year, scenario, target, weather, features
                    )

                    records.append(record)

                    completed += 1

                    new_simulations += 1

                elapsed = time.perf_counter() - start

                print(
                    f"Completed {year}: "
                    f"{completed}/{EXPECTED_TOTAL} "
                    f"({100 * completed / EXPECTED_TOTAL:.1f}%) "
                    f"| Elapsed: {elapsed / 60:.2f} min"
                )

            batch = pd.DataFrame(records)

            verify_batch(batch, location, scenario)

            temporary_path = cache_path.with_suffix(".tmp")

            batch.to_csv(temporary_path, index=False)

            temporary_path.replace(cache_path)

            cache_hash_path.write_text(sha256(cache_path))

            all_results.append(batch)

    dataset = pd.concat(all_results, ignore_index=True)

    dataset = dataset.sort_values(GROUPS + ["IrrigationTarget"]).reset_index(drop=True)

    print("\nVERIFYING COMPLETE DATASET")

    assert len(dataset) == EXPECTED_TOTAL

    assert dataset["SimulationID"].is_unique

    assert not dataset.isna().any().any()

    assert not dataset.duplicated(GROUPS + ["IrrigationTarget"]).any()

    context_sizes = dataset.groupby(GROUPS).size()

    assert (context_sizes == len(TARGETS)).all()

    assert len(context_sizes) == EXPECTED_CONTEXTS

    assert set(dataset["Region"]) == set(LOCATIONS)

    assert set(dataset["Year"]) == set(YEARS)

    assert set(dataset["Scenario"]) == set(SCENARIOS)

    for _, group in dataset.groupby(GROUPS):
        assert sorted(group["IrrigationTarget"].tolist()) == sorted(TARGETS)

    location_year_groups = dataset.groupby(["Region", "Year"]).ngroups

    assert location_year_groups == 24

    historical_rows = int((dataset["Scenario"] == "historical").sum())

    shifted_rows = int((dataset["Scenario"] != "historical").sum())

    assert historical_rows == 264

    assert shifted_rows == 2112

    required_features = verify_feature_schema(dataset)

    output = TEST_DIR / "independent_seasonal_features.csv"

    dataset.to_csv(output, index=False)

    # Save separate outcome-free inference inputs.

    inference_inputs = dataset.drop(columns=OUTCOME_COLUMNS)

    assert not (set(OUTCOME_COLUMNS) & set(inference_inputs.columns))

    inference_path = TEST_DIR / "independent_inputs.csv"

    inference_inputs.to_csv(inference_path, index=False)

    # Save simulation outcomes separately for scoring.

    outcomes = dataset[
        ["SimulationID", "Region", "Year", "Scenario", "IrrigationTarget"]
        + OUTCOME_COLUMNS
    ].copy()

    outcomes_path = TEST_DIR / "independent_outcomes.csv"

    outcomes.to_csv(outcomes_path, index=False)

    context_columns = (
        GROUPS
        + ["AgriculturalRegion"]
        + [feature for feature in required_features if feature != "IrrigationTarget"]
    )

    contexts = dataset[context_columns].drop_duplicates()

    assert len(contexts) == EXPECTED_CONTEXTS

    contexts.to_csv(TEST_DIR / "independent_contexts.csv", index=False)

    verify_manifest(ROOT)

    verify_manifest(BASELINES)

    verify_live_sources()

    metadata = {
        "Version": "V6",
        "DatasetRows": len(dataset),
        "DatasetColumns": len(dataset.columns),
        "IndependentLocations": len(LOCATIONS),
        "Years": YEARS,
        "Scenarios": len(SCENARIOS),
        "IrrigationTargets": TARGETS,
        "DecisionContexts": len(context_sizes),
        "LocationYearGroups": location_year_groups,
        "HistoricalSimulations": historical_rows,
        "ShiftedSimulations": shifted_rows,
        "HistoricalContexts": historical_rows // len(TARGETS),
        "ShiftedContexts": shifted_rows // len(TARGETS),
        "StandardModelFeatures": 10,
        "TemporalModelFeatures": 69,
        "MissingValues": int(dataset.isna().sum().sum()),
        "NewSimulations": new_simulations,
        "CachedSimulations": cached_simulations,
        "TotalDevelopmentSimulations": 5874,
        "TotalProjectSimulations": 5874 + len(dataset),
        "DatasetSHA256": sha256(output),
        "InferenceInputsSHA256": sha256(inference_path),
        "OutcomesSHA256": sha256(outcomes_path),
        "V6ManifestSHA256": sha256(ROOT / "manifest.json"),
        "BaselineManifestSHA256": sha256(BASELINES / "manifest.json"),
        "GenerationTimestampUTC": (datetime.now(UTC).isoformat()),
        "RuntimeSeconds": (time.perf_counter() - start),
        "ModelsRetrained": False,
        "ModelEvaluationPerformed": False,
    }

    with open(TEST_DIR / "simulation_metadata.json", "w") as file:
        json.dump(metadata, file, indent=2)

    print("\nINDEPENDENT DATASET SUMMARY")

    print("Dataset shape:", dataset.shape)

    print("Total simulations:", len(dataset))

    print("Decision contexts:", len(context_sizes))

    print("Location-year groups:", location_year_groups)

    print("\nSimulations per location:")

    print(dataset["Region"].value_counts())

    print("\nSimulations per scenario:")

    print(dataset["Scenario"].value_counts())

    print("\nSimulations per year:")

    print(dataset["Year"].value_counts())

    print("\nSIMULATION METADATA")

    print(json.dumps(metadata, indent=2))

    print("\nSaved files:")

    print(output)

    print(inference_path)

    print(outcomes_path)

    print(TEST_DIR / "independent_contexts.csv")

    print(TEST_DIR / "simulation_metadata.json")

    print("\nALL INDEPENDENT SIMULATIONS COMPLETE")


if __name__ == "__main__":
    main()
