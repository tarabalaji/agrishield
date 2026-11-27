from pathlib import Path

import pandas as pd

from climate_shift import SCENARIOS, generate_shifted_weather
from seasonal_features import extract_weather_features
from simulator import simulate_maize

DATA_DIR = Path("data")

REGIONS = {"california": 0, "nebraska": 1, "texas": 2}

YEARS = range(2019, 2026)
TARGETS = range(0, 101, 10)

SHIFTED_SCENARIOS = [name for name in SCENARIOS if name != "historical"]


def generate_shifted_dataset():

    records = []

    total = len(REGIONS) * len(YEARS) * len(TARGETS) * len(SHIFTED_SCENARIOS)

    completed = 0

    for region, region_code in REGIONS.items():
        for scenario in SHIFTED_SCENARIOS:
            weather = generate_shifted_weather(region, scenario)

            for year in YEARS:
                features = extract_weather_features(region, year, weather)

                for target in TARGETS:
                    simulation = simulate_maize(
                        region=region,
                        year=year,
                        irrigation_target=target,
                        weather=weather,
                    )

                    seasonal = simulation["seasonal"].iloc[0]

                    flux = simulation["water_flux"]

                    flux = flux[
                        (flux["dap"] > 0) & (flux["season_counter"] == 0)
                    ].copy()

                    valid = flux["TrPot"] > 1e-6

                    stress = (
                        1 - flux.loc[valid, "Tr"] / flux.loc[valid, "TrPot"]
                    ).clip(0, 1)

                    record = {
                        "SimulationID": f"{region}_{year}_{target}_{scenario}",
                        "Region": region,
                        "RegionCode": region_code,
                        "Year": year,
                        "Scenario": scenario,
                        "IrrigationTarget": target,
                        "Split": "adaptation" if year <= 2021 else "test",
                        "MeanSoilWater": flux["Wr"].mean(),
                        "TotalActualET": (flux["Es"] + flux["Tr"]).sum(),
                        "MeanWaterStress": stress.mean(),
                        "Dry yield (tonne/ha)": seasonal["Dry yield (tonne/ha)"],
                        "Seasonal irrigation (mm)": seasonal[
                            "Seasonal irrigation (mm)"
                        ],
                    }

                    record.update(features)

                    records.append(record)

                    completed += 1

                    print(
                        f"[{completed}/{total}] "
                        f"{region} | {year} | "
                        f"{scenario} | {target}%"
                    )

    data = pd.DataFrame(records)

    assert len(data) == total
    assert data["SimulationID"].is_unique

    data.to_csv(DATA_DIR / "shifted_seasonal_features.csv", index=False)

    print("\nSHIFTED DATASET COMPLETE")

    print("Dataset shape:", data.shape)

    print("\nDataset splits:")
    print(data["Split"].value_counts())

    print("\nScenario counts:")
    print(data["Scenario"].value_counts())

    print("\nMissing values:")
    print(data.isna().sum())


if __name__ == "__main__":
    generate_shifted_dataset()
