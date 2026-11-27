from pathlib import Path

import numpy as np
import pandas as pd
from aquacrop import (
    AquaCropModel,
    Crop,
    InitialWaterContent,
    IrrigationManagement,
    Soil,
)

DATA_DIR = Path("data")

REGION_LATITUDES = {"california": 36.7378, "nebraska": 40.9264, "texas": 33.5779}


def calculate_et0(df, latitude):

    latitude_rad = np.radians(latitude)
    day = df["Date"].dt.day_of_year.to_numpy()

    # Inverse relative Earth-Sun distance
    dr = 1 + 0.033 * np.cos(2 * np.pi * day / 365)

    # Solar declination
    delta = 0.409 * np.sin(2 * np.pi * day / 365 - 1.39)

    # Sunset hour angle
    ws = np.arccos(np.clip(-np.tan(latitude_rad) * np.tan(delta), -1, 1))

    # Extraterrestrial radiation (MJ/m²/day)
    ra = (
        (24 * 60 / np.pi)
        * 0.0820
        * dr
        * (
            ws * np.sin(latitude_rad) * np.sin(delta)
            + np.cos(latitude_rad) * np.cos(delta) * np.sin(ws)
        )
    )

    tmin = df["MinTemp"]
    tmax = df["MaxTemp"]
    tmean = (tmin + tmax) / 2

    # Hargreaves-Samani reference ET (mm/day)
    et0 = 0.0023 * (tmean + 17.8) * np.sqrt(np.maximum(tmax - tmin, 0)) * ra * 0.408

    return np.maximum(et0, 0.1)


def prepare_region_weather(region):

    df = pd.read_csv(DATA_DIR / f"{region}_weather.csv", parse_dates=["Date"])

    df = df.sort_values("Date").reset_index(drop=True)

    df["ReferenceET"] = calculate_et0(df, REGION_LATITUDES[region])

    weather = df[["MinTemp", "MaxTemp", "Precipitation", "ReferenceET", "Date"]].copy()

    return weather


def simulate_maize(region, year, irrigation_target, weather=None):

    if weather is None:
        weather = prepare_region_weather(region)
    else:
        weather = weather.copy()

    model = AquaCropModel(
        sim_start_time=f"{year}/04/01",
        sim_end_time=f"{year}/11/30",
        weather_df=weather,
        soil=Soil(soil_type="Loam"),
        crop=Crop("Maize", planting_date="04/15"),
        initial_water_content=InitialWaterContent(value=["FC"]),
        irrigation_management=IrrigationManagement(
            irrigation_method=1, SMT=[irrigation_target] * 4
        ),
    )

    model.run_model(till_termination=True)

    return {
        "seasonal": model.get_simulation_results(),
        "water_storage": model.get_water_storage(),
        "water_flux": model.get_water_flux(),
        "crop_growth": model.get_crop_growth(),
    }


if __name__ == "__main__":
    results = simulate_maize(region="california", year=2020, irrigation_target=50)

    for name, df in results.items():
        print(f"\n{name.upper()}")
        print("Shape:", df.shape)
        print("Columns:", df.columns.tolist())
        print(df.head().to_string(index=False))
