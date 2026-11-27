from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

REGIONS = {
    "california": (36.7378, -119.7871),
    "nebraska": (40.9264, -98.3420),
    "texas": (33.5779, -101.8552),
}

START_DATE = "20000101"
END_DATE = "20251231"

BASE_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"


def download_weather(region, latitude, longitude):

    params = {
        "parameters": "T2M_MIN,T2M_MAX,PRECTOTCORR,RH2M,WS2M,ALLSKY_SFC_SW_DWN",
        "community": "AG",
        "longitude": longitude,
        "latitude": latitude,
        "start": START_DATE,
        "end": END_DATE,
        "format": "JSON",
    }

    print(f"Downloading weather data for {region}...")

    response = requests.get(BASE_URL, params=params, timeout=180)
    response.raise_for_status()

    data = response.json()["properties"]["parameter"]

    df = pd.DataFrame(data)

    df.index = pd.to_datetime(df.index, format="%Y%m%d")

    df.index.name = "Date"
    df = df.sort_index()
    df = df.replace(-999, float("nan"))

    df = df.rename(
        columns={
            "T2M_MIN": "MinTemp",
            "T2M_MAX": "MaxTemp",
            "PRECTOTCORR": "Precipitation",
            "RH2M": "Humidity",
            "WS2M": "WindSpeed",
            "ALLSKY_SFC_SW_DWN": "SolarRadiation",
        }
    )

    filepath = DATA_DIR / f"{region}_weather.csv"
    df.to_csv(filepath)

    print(f"Saved {len(df)} observations to {filepath}")
    print(f"Missing values: {df.isna().sum().sum()}")

    return df


if __name__ == "__main__":
    for region, coordinates in REGIONS.items():
        download_weather(region, *coordinates)

    print("Weather data collection complete.")
