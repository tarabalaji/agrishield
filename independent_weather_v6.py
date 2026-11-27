import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path("frozen_agrishield_v6")

BASELINES = Path("frozen_v6_baselines")

OUTPUT = Path("independent_test_v6")

WEATHER = OUTPUT / "weather"

WEATHER.mkdir(parents=True, exist_ok=True)

API = "https://power.larc.nasa.gov/api/temporal/daily/point"

PARAMETERS = {
    "T2M_MIN": "MinTemp",
    "T2M_MAX": "MaxTemp",
    "PRECTOTCORR": "Precipitation",
    "RH2M": "Humidity",
    "WS2M": "WindSpeed",
    "ALLSKY_SFC_SW_DWN": "SolarRadiation",
}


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


def download_weather(location, specification, years):

    parameters = {
        "parameters": ",".join(PARAMETERS),
        "community": "AG",
        "longitude": specification["longitude"],
        "latitude": specification["latitude"],
        "start": f"{min(years)}0101",
        "end": f"{max(years)}1231",
        "format": "JSON",
    }

    response = None

    for attempt in range(3):
        try:
            response = requests.get(API, params=parameters, timeout=180)

            response.raise_for_status()

            payload = response.json()

            break

        except (requests.RequestException, ValueError) as error:
            print(f"  Attempt {attempt + 1} failed: {error}")

            if attempt == 2:
                raise

            time.sleep(5 * (attempt + 1))

    raw = payload["properties"]["parameter"]

    weather = pd.DataFrame(raw)

    weather.index = pd.to_datetime(weather.index, format="%Y%m%d")

    weather.index.name = "Date"

    weather = weather.rename(columns=PARAMETERS).sort_index()

    weather = weather[list(PARAMETERS.values())]

    weather = weather.replace(-999, np.nan)

    weather = weather.reset_index()

    expected_dates = pd.date_range(
        f"{min(years)}-01-01", f"{max(years)}-12-31", freq="D"
    )

    assert len(weather) == len(expected_dates)

    assert np.array_equal(weather["Date"].to_numpy(), expected_dates.to_numpy())

    assert not weather.isna().any().any()

    assert not weather["Date"].duplicated().any()

    assert (weather["MaxTemp"] >= weather["MinTemp"]).all()

    assert (weather["Precipitation"] >= 0).all()

    assert weather["Humidity"].between(0, 100).all()

    assert (weather["WindSpeed"] >= 0).all()

    assert (weather["SolarRadiation"] >= 0).all()

    path = WEATHER / f"{location}_weather.csv"

    weather.to_csv(path, index=False)

    metadata = {
        "Location": location,
        "RequestedCoordinates": specification,
        "ReturnedGeometry": payload.get("geometry"),
        "NASAHeader": payload.get("header"),
        "NASAParameters": payload.get("parameters"),
        "RequestURL": response.url,
        "Rows": len(weather),
        "MissingValues": int(weather.isna().sum().sum()),
        "StartDate": str(weather["Date"].min().date()),
        "EndDate": str(weather["Date"].max().date()),
        "SHA256": sha256(path),
    }

    with open(WEATHER / f"{location}_metadata.json", "w") as file:
        json.dump(metadata, file, indent=2)

    return weather, metadata


def compare_weather(name_a, data_a, name_b, data_b):

    columns = list(PARAMETERS.values())

    merged = data_a.merge(
        data_b, on="Date", suffixes=("_a", "_b"), validate="one_to_one"
    )

    assert len(merged) == 1461

    correlations = []

    identical = True

    for column in columns:
        a = merged[f"{column}_a"].to_numpy()

        b = merged[f"{column}_b"].to_numpy()

        if not np.array_equal(a, b):
            identical = False

        correlation = np.corrcoef(a, b)[0, 1]

        correlations.append(correlation)

    return {
        "LocationA": name_a,
        "LocationB": name_b,
        "ComparedDays": len(merged),
        "IdenticalWeather": identical,
        "MeanWeatherCorrelation": float(np.nanmean(correlations)),
        "MaximumVariableCorrelation": float(np.nanmax(correlations)),
    }


def main():

    start = time.perf_counter()

    print("\nAGRISHIELD V6 INDEPENDENT WEATHER COLLECTION")

    verify_manifest(ROOT)

    baseline_manifest = verify_manifest(BASELINES)

    assert baseline_manifest["V6ManifestSHA256"] == (sha256(ROOT / "manifest.json"))

    with open(ROOT / "independent_protocol.json") as file:
        protocol = json.load(file)

    locations = protocol["IndependentLocations"]

    years = protocol["Years"]

    assert len(locations) == 6

    assert years == [2022, 2023, 2024, 2025]

    collected = {}

    summaries = []

    print("\nDOWNLOADING INDEPENDENT WEATHER")

    for name, specification in locations.items():
        print(f"\nLOCATION: {name}")

        print("Coordinates:", specification["latitude"], specification["longitude"])

        weather, metadata = download_weather(name, specification, years)

        collected[name] = weather

        summaries.append(
            {
                "Location": name,
                "Region": specification["region"],
                "Latitude": specification["latitude"],
                "Longitude": specification["longitude"],
                "Rows": len(weather),
                "MissingValues": metadata["MissingValues"],
                "MeanMaxTemp": weather["MaxTemp"].mean(),
                "MeanMinTemp": weather["MinTemp"].mean(),
                "TotalPrecipitation": (weather["Precipitation"].sum()),
                "MaximumTemperature": (weather["MaxTemp"].max()),
                "SHA256": metadata["SHA256"],
            }
        )

        print("  Weather rows:", len(weather))

        print("  Missing values:", metadata["MissingValues"])

        print("  Weather verification: PASSED")

    summary = pd.DataFrame(summaries)

    assert summary["Rows"].sum() == 8766

    summary.to_csv(OUTPUT / "weather_summary.csv", index=False)

    # Compare against every previous development location.

    development = {}

    original_locations = ["california", "nebraska", "texas"]

    former_holdout_locations = [
        "bakersfield",
        "modesto",
        "kearney",
        "norfolk",
        "plainview",
        "amarillo",
    ]

    for name in original_locations:
        path = Path(f"data/{name}_weather.csv")

        weather = pd.read_csv(path, parse_dates=["Date"])

        weather = weather[weather["Date"].dt.year.isin(years)].copy()

        assert len(weather) == 1461

        development[name] = weather

    for name in former_holdout_locations:
        path = Path(f"independent_test_v2/weather/{name}_weather.csv")

        weather = pd.read_csv(path, parse_dates=["Date"])

        weather = weather[weather["Date"].dt.year.isin(years)].copy()

        assert len(weather) == 1461

        development[name] = weather

    comparisons = []

    print("\nVERIFYING WEATHER SEPARATION")

    for name, weather in collected.items():
        for old_name, old_weather in development.items():
            result = compare_weather(name, weather, old_name, old_weather)

            result["ComparisonType"] = "Independent vs Development"

            comparisons.append(result)

    names = list(collected)

    for i, name_a in enumerate(names):
        for name_b in names[i + 1 :]:
            result = compare_weather(
                name_a, collected[name_a], name_b, collected[name_b]
            )

            result["ComparisonType"] = "Independent vs Independent"

            comparisons.append(result)

    separation = pd.DataFrame(comparisons)

    assert len(separation) == 69

    separation.to_csv(OUTPUT / "weather_separation.csv", index=False)

    duplicates = separation[separation["IdenticalWeather"]]

    print("\nWEATHER SUMMARY\n")

    print(summary.drop(columns=["SHA256"]).to_string(index=False))

    print("\nHIGHEST WEATHER CORRELATIONS\n")

    print(
        separation.sort_values("MeanWeatherCorrelation", ascending=False)
        .head(15)
        .to_string(index=False)
    )

    metadata = {
        "Version": "V6",
        "IndependentLocations": len(locations),
        "DevelopmentLocationsCompared": len(development),
        "Years": years,
        "TotalWeatherRows": int(summary["Rows"].sum()),
        "MissingValues": int(summary["MissingValues"].sum()),
        "WeatherComparisons": len(separation),
        "IdenticalWeatherPairs": len(duplicates),
        "MaximumMeanWeatherCorrelation": float(
            separation["MeanWeatherCorrelation"].max()
        ),
        "V6ManifestSHA256": sha256(ROOT / "manifest.json"),
        "BaselineManifestSHA256": sha256(BASELINES / "manifest.json"),
        "RuntimeSeconds": (time.perf_counter() - start),
    }

    with open(OUTPUT / "weather_collection_metadata.json", "w") as file:
        json.dump(metadata, file, indent=2)

    print("\nCOLLECTION METADATA")

    print(json.dumps(metadata, indent=2))

    assert len(duplicates) == 0, (
        "Identical weather detected. Review separation before simulation."
    )

    verify_manifest(ROOT)

    verify_manifest(BASELINES)

    print("\nAGRISHIELD V6 WEATHER COLLECTION COMPLETE")


if __name__ == "__main__":
    main()
