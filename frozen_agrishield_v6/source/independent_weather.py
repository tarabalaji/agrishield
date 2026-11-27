import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import requests

TEST_DIR = Path("independent_test")
WEATHER_DIR = TEST_DIR / "weather"

WEATHER_DIR.mkdir(exist_ok=True)

with open(TEST_DIR / "test_protocol.json") as file:
    protocol = json.load(file)

LOCATIONS = protocol["locations"]

PARAMETERS = {
    "T2M_MIN": "MinTemp",
    "T2M_MAX": "MaxTemp",
    "PRECTOTCORR": "Precipitation",
    "RH2M": "Humidity",
    "WS2M": "WindSpeed",
    "ALLSKY_SFC_SW_DWN": "SolarRadiation",
}

START = "20220101"
END = "20251231"

API_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

EXPECTED_DATES = pd.date_range("2022-01-01", "2025-12-31", freq="D")

EXPECTED_ROWS = len(EXPECTED_DATES)

weather_data = {}
metadata = []


def download_weather(name, location):

    params = {
        "parameters": ",".join(PARAMETERS),
        "community": "AG",
        "longitude": location["longitude"],
        "latitude": location["latitude"],
        "start": START,
        "end": END,
        "format": "JSON",
    }

    response = requests.get(API_URL, params=params, timeout=180)

    response.raise_for_status()

    payload = response.json()

    df = pd.DataFrame(payload["properties"]["parameter"])

    df.index = pd.to_datetime(df.index, format="%Y%m%d")

    df.index.name = "Date"

    df = df.rename(columns=PARAMETERS)

    df = df.sort_index()

    df = df[list(PARAMETERS.values())]

    df = df.replace(-999, np.nan)

    assert len(df) == EXPECTED_ROWS

    assert df.index.equals(EXPECTED_DATES)

    assert not df.isna().any().any()

    assert np.isfinite(df.to_numpy()).all()

    assert (df["MinTemp"] <= df["MaxTemp"]).all()

    assert (df["Precipitation"] >= 0).all()

    assert (df["Humidity"].between(0, 100)).all()

    assert (df["WindSpeed"] >= 0).all()

    assert (df["SolarRadiation"] >= 0).all()

    output = WEATHER_DIR / f"{name}_weather.csv"

    df.to_csv(output)

    with open(WEATHER_DIR / f"{name}_metadata.json", "w") as file:
        json.dump(
            {
                "requested_coordinates": location,
                "geometry": payload.get("geometry"),
                "header": payload.get("header"),
                "parameters": payload.get("parameters"),
                "source_url": response.url,
            },
            file,
            indent=4,
        )

    return df


# Download independent weather data.

for name, location in LOCATIONS.items():
    print(f"\nDOWNLOADING: {name.upper()}")

    df = download_weather(name, location)

    weather_data[name] = df

    metadata.append(
        {
            "Location": name,
            "Region": location["region"],
            "Latitude": location["latitude"],
            "Longitude": location["longitude"],
            "Rows": len(df),
            "MissingValues": int(df.isna().sum().sum()),
            "MeanMaxTemp": df["MaxTemp"].mean(),
            "MeanMinTemp": df["MinTemp"].mean(),
            "AnnualPrecipitation": (df["Precipitation"].sum() / 4),
            "SHA256": hashlib.sha256(
                (WEATHER_DIR / f"{name}_weather.csv").read_bytes()
            ).hexdigest(),
        }
    )

    print("Rows:", len(df))
    print("Missing values:", df.isna().sum().sum())
    print("Weather validation: PASSED")


# Load original weather data for comparison.

original_weather = {}

for region in ["california", "nebraska", "texas"]:
    df = pd.read_csv(f"data/{region}_weather.csv", parse_dates=["Date"])

    df = df.set_index("Date").sort_index()

    df = df.loc["2022-01-01":"2025-12-31", list(PARAMETERS.values())]

    assert df.index.equals(EXPECTED_DATES)

    original_weather[region] = df


# Compare meteorological inputs.

METEOROLOGICAL_COLUMNS = [
    "MinTemp",
    "MaxTemp",
    "Precipitation",
    "Humidity",
    "WindSpeed",
]

all_weather = {**original_weather, **weather_data}

comparisons = []

for first, second in combinations(all_weather, 2):
    # Skip original-original comparisons.

    if first in original_weather and second in original_weather:
        continue

    a = all_weather[first][METEOROLOGICAL_COLUMNS]

    b = all_weather[second][METEOROLOGICAL_COLUMNS]

    identical = np.isclose(a.to_numpy(), b.to_numpy(), rtol=0, atol=1e-8)

    same_weather = bool(identical.all())

    comparisons.append(
        {
            "LocationA": first,
            "LocationB": second,
            "IdenticalMeteorology": same_weather,
            "IdenticalValuePercent": (100 * identical.mean()),
            "MaxTempCorrelation": (a["MaxTemp"].corr(b["MaxTemp"])),
            "MaxTempMAE": np.abs(a["MaxTemp"] - b["MaxTemp"]).mean(),
            "PrecipitationMAE": np.abs(a["Precipitation"] - b["Precipitation"]).mean(),
        }
    )


comparison_df = pd.DataFrame(comparisons)

metadata_df = pd.DataFrame(metadata)

metadata_df.to_csv(TEST_DIR / "weather_summary.csv", index=False)

comparison_df.to_csv(TEST_DIR / "weather_separation.csv", index=False)

print("\nWEATHER SUMMARY\n")

print(metadata_df.drop(columns=["SHA256"]).to_string(index=False))

print("\nWEATHER SEPARATION\n")

print(comparison_df.to_string(index=False))

duplicates = comparison_df[comparison_df["IdenticalMeteorology"]]

if len(duplicates) > 0:
    print("\nWARNING: DUPLICATE WEATHER INPUTS")

    print(duplicates.to_string(index=False))

    raise RuntimeError(
        "Resolve duplicate weather locations before running simulations."
    )

print("\nDistinct meteorological inputs: PASSED")

print("Independent locations:", len(weather_data))

print("Total daily weather records:", sum(len(df) for df in weather_data.values()))

print("Missing weather values:", metadata_df["MissingValues"].sum())

print("\nINDEPENDENT WEATHER COLLECTION COMPLETE")
