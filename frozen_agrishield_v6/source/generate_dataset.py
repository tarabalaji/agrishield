from pathlib import Path

import numpy as np
import pandas as pd

from simulator import prepare_region_weather, simulate_maize

DATA_DIR = Path("data")

REGIONS = ["california", "nebraska", "texas"]
YEARS = range(2000, 2026)
TARGETS = range(0, 101, 10)


def process_simulation(region, year, target, weather):

    results = simulate_maize(region, year, target)

    seasonal = results["seasonal"].copy()
    storage = results["water_storage"].copy()
    flux = results["water_flux"].copy()
    growth = results["crop_growth"].copy()
    storage = storage[storage["dap"] > 0].copy()

    flux = flux[(flux["dap"] > 0) & (flux["season_counter"] == 0)].copy()

    growth = growth[(growth["dap"] > 0) & (growth["season_counter"] == 0)].copy()
    # Merge daily simulation outputs
    daily = storage.drop(columns=["growing_season", "dap"]).merge(
        flux, on="time_step_counter", validate="one_to_one"
    )

    daily = daily.merge(
        growth.drop(columns=["season_counter", "dap"]),
        on="time_step_counter",
        validate="one_to_one",
    )

    # Keep active growing-season observations
    daily = daily[(daily["season_counter"] == 0) & (daily["dap"] > 0)].copy()

    # Reconstruct calendar dates
    daily["Date"] = pd.Timestamp(f"{year}-04-01") + pd.to_timedelta(
        daily["time_step_counter"], unit="D"
    )

    # Attach weather variables
    daily = daily.merge(weather, on="Date", how="left", validate="one_to_one")

    # Calculate prediction targets
    daily["ActualET"] = daily["Es"] + daily["Tr"]

    daily["WaterStress"] = np.nan

    valid = daily["TrPot"] > 1e-6

    daily.loc[valid, "WaterStress"] = (
        1 - daily.loc[valid, "Tr"] / daily.loc[valid, "TrPot"]
    ).clip(0, 1)

    # Add simulation identifiers
    simulation_id = f"{region}_{year}_{target}"

    for df in [daily, seasonal]:
        df["SimulationID"] = simulation_id
        df["Region"] = region
        df["Year"] = year
        df["IrrigationTarget"] = target

    return daily, seasonal


def generate_dataset():

    daily_records = []
    seasonal_records = []

    total = len(REGIONS) * len(YEARS) * len(TARGETS)
    completed = 0

    for region in REGIONS:
        weather = prepare_region_weather(region)

        for year in YEARS:
            for target in TARGETS:
                daily, seasonal = process_simulation(region, year, target, weather)

                daily_records.append(daily)
                seasonal_records.append(seasonal)

                completed += 1

                print(f"[{completed}/{total}] {region} | {year} | {target}%")

    daily_df = pd.concat(daily_records, ignore_index=True)

    seasonal_df = pd.concat(seasonal_records, ignore_index=True)

    daily_df.to_csv(DATA_DIR / "daily_simulations.csv", index=False)

    seasonal_df.to_csv(DATA_DIR / "seasonal_simulations.csv", index=False)

    print("\nDATASET GENERATION COMPLETE")
    print("Daily dataset:", daily_df.shape)
    print("Seasonal dataset:", seasonal_df.shape)

    print("\nMissing values:")
    print(daily_df.isna().sum())


if __name__ == "__main__":
    generate_dataset()
