import numpy as np
import pandas as pd

from climate_shift import generate_shifted_weather
from simulator import prepare_region_weather


def longest_streak(condition):

    longest = 0
    current = 0

    for value in condition:
        if value:
            current += 1
            longest = max(longest, current)
        else:
            current = 0

    return longest


def count_events(condition, minimum_length):

    events = 0
    current = 0

    for value in condition:
        if value:
            current += 1
        else:
            if current >= minimum_length:
                events += 1
            current = 0

    if current >= minimum_length:
        events += 1

    return events


def extract_temporal_features(weather, year):

    weather = weather.copy()

    weather["Date"] = pd.to_datetime(weather["Date"])

    season = (
        weather[
            (weather["Date"] >= f"{year}-04-01") & (weather["Date"] <= f"{year}-09-30")
        ]
        .sort_values("Date")
        .copy()
    )

    assert len(season) == 183

    tmax = season["MaxTemp"].to_numpy()
    tmin = season["MinTemp"].to_numpy()

    rain = season["Precipitation"].to_numpy()
    et = season["ReferenceET"].to_numpy()

    mean_temp = (tmax + tmin) / 2

    hot = tmax > 35
    extreme_hot = tmax > 40
    dry = rain < 1

    total_rain = rain.sum()
    total_et = et.sum()

    features = {
        # Heat exposure
        "LongestHeatwave": longest_streak(hot),
        "HeatwaveEvents": count_events(hot, 3),
        "ExtremeHeatDays": extreme_hot.sum(),
        "CumulativeHeatStress": np.maximum(tmax - 35, 0).sum(),
        "WarmNightDays": (tmin > 20).sum(),
        "GrowingDegreeDays": np.maximum(mean_temp - 10, 0).sum(),
        # Drought
        "LongestDrySpell": longest_streak(dry),
        "DrySpellEvents": count_events(dry, 7),
        "ExtendedDrySpellEvents": count_events(dry, 14),
        "CumulativeWaterDeficit": np.maximum(et - rain, 0).sum(),
        # Rainfall distribution
        "RainfallVariability": rain.std(),
        "RainyDays": (rain >= 1).sum(),
        "HeavyRainDays": (rain >= 20).sum(),
        "MaximumDailyRainfall": rain.max(),
        "RainfallConcentration": (np.sort(rain)[-10:].sum() / max(total_rain, 1e-8)),
        # Water availability
        "SeasonalWaterBalance": (total_rain - total_et),
        "PrecipitationETRatio": (total_rain / max(total_et, 1e-8)),
    }

    # Monthly climate fingerprints

    for month in range(4, 10):
        monthly = season[season["Date"].dt.month == month]

        prefix = f"Month{month}"

        monthly_rain = monthly["Precipitation"].sum()

        monthly_et = monthly["ReferenceET"].sum()

        features.update(
            {
                f"{prefix}_MeanMaxTemp": monthly["MaxTemp"].mean(),
                f"{prefix}_MeanMinTemp": monthly["MinTemp"].mean(),
                f"{prefix}_Precipitation": monthly_rain,
                f"{prefix}_ReferenceET": monthly_et,
                f"{prefix}_HotDays": (monthly["MaxTemp"] > 35).sum(),
                f"{prefix}_DryDays": (monthly["Precipitation"] < 1).sum(),
                f"{prefix}_WaterBalance": monthly_rain - monthly_et,
            }
        )

    return features


if __name__ == "__main__":
    region = "california"
    year = 2020

    scenarios = [
        "historical",
        "extreme_heatwave",
        "prolonged_dry_spell",
        "rainfall_redistribution",
        "compound_extreme",
    ]

    results = []

    for scenario in scenarios:
        if scenario == "historical":
            weather = prepare_region_weather(region)

        else:
            weather = generate_shifted_weather(region, scenario)

        features = extract_temporal_features(weather, year)

        results.append({"Scenario": scenario, **features})

    results = pd.DataFrame(results)

    assert not results.isna().any().any()

    assert np.isfinite(results.drop(columns=["Scenario"]).to_numpy()).all()

    columns = [
        "Scenario",
        "LongestHeatwave",
        "CumulativeHeatStress",
        "LongestDrySpell",
        "RainfallConcentration",
        "SeasonalWaterBalance",
    ]

    print("\nTEMPORAL FEATURE VERIFICATION\n")

    print(results[columns].to_string(index=False))

    print("\nNew temporal features:", len(features))

    print("Missing values:", results.isna().sum().sum())

    print("\nTEMPORAL FEATURE TEST PASSED")
