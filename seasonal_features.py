from pathlib import Path

import pandas as pd

from simulator import prepare_region_weather

DATA_DIR = Path("data")


def extract_weather_features(region, year, weather=None):

    if weather is None:
        weather = prepare_region_weather(region)

    # Fixed planning window, independent of actual harvest
    weather = weather[weather["Date"].between(f"{year}-04-01", f"{year}-09-30")]

    return {
        "MeanMinTemp": weather["MinTemp"].mean(),
        "MeanMaxTemp": weather["MaxTemp"].mean(),
        "TotalPrecipitation": weather["Precipitation"].sum(),
        "TotalReferenceET": weather["ReferenceET"].sum(),
        "HotDays": (weather["MaxTemp"] > 35).sum(),
        "DryDays": (weather["Precipitation"] < 1).sum(),
        "MaxTemperature": weather["MaxTemp"].max(),
        "TemperatureVariability": weather["MaxTemp"].std(),
    }


def prepare_seasonal_features():

    daily = pd.read_csv(DATA_DIR / "prepared_daily.csv")

    seasonal = pd.read_csv(DATA_DIR / "prepared_seasonal.csv")

    # Aggregate agricultural simulation outputs
    aggregates = (
        daily.groupby("SimulationID")
        .agg(
            MeanSoilWater=("Wr", "mean"),
            TotalActualET=("ActualET", "sum"),
            MeanWaterStress=("WaterStress", "mean"),
        )
        .reset_index()
    )

    seasonal = seasonal.merge(aggregates, on="SimulationID", validate="one_to_one")

    weather_records = []

    for region, year in (
        seasonal[["Region", "Year"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    ):
        features = extract_weather_features(region, year)

        features["Region"] = region
        features["Year"] = year

        weather_records.append(features)

    seasonal = seasonal.merge(
        pd.DataFrame(weather_records), on=["Region", "Year"], validate="many_to_one"
    )

    seasonal["RegionCode"] = seasonal["Region"].map(
        {"california": 0, "nebraska": 1, "texas": 2}
    )

    seasonal.to_csv(DATA_DIR / "seasonal_features.csv", index=False)

    print("Seasonal feature dataset:", seasonal.shape)

    print("\nMissing values:")
    print(seasonal.isna().sum())

    print("\nAgricultural target statistics:")

    print(
        seasonal[
            [
                "MeanSoilWater",
                "TotalActualET",
                "MeanWaterStress",
                "Dry yield (tonne/ha)",
                "Seasonal irrigation (mm)",
            ]
        ].describe()
    )


if __name__ == "__main__":
    prepare_seasonal_features()
