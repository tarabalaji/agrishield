import numpy as np
import pandas as pd

from simulator import (
    REGION_LATITUDES,
    calculate_et0,
    prepare_region_weather,
    simulate_maize,
)

SCENARIOS = {
    "historical": {"temperature": 0, "precipitation": 1.0},
    "moderate_warming": {"temperature": 2, "precipitation": 1.0},
    "severe_warming": {"temperature": 4, "precipitation": 1.0},
    "drought": {"temperature": 0, "precipitation": 0.7},
    "compound_shift": {"temperature": 4, "precipitation": 0.7},
    "extreme_heatwave": {"temperature": 0, "precipitation": 1.0, "heatwave": True},
    "prolonged_dry_spell": {"temperature": 0, "precipitation": 1.0, "dry_spell": True},
    "rainfall_redistribution": {
        "temperature": 0,
        "precipitation": 1.0,
        "redistribution": True,
    },
    "compound_extreme": {
        "temperature": 3,
        "precipitation": 0.7,
        "heatwave": True,
        "dry_spell": True,
    },
}


def apply_heatwave(weather):

    month = weather["Date"].dt.month
    day = weather["Date"].dt.day

    mask = (month == 7) & day.between(10, 23)

    weather.loc[mask, "MinTemp"] += 7
    weather.loc[mask, "MaxTemp"] += 7

    return weather


def apply_dry_spell(weather):

    month = weather["Date"].dt.month
    day = weather["Date"].dt.day

    mask = ((month == 7) & (day >= 1)) & (day <= 30)

    weather.loc[mask, "Precipitation"] = 0

    return weather


def redistribute_rainfall(weather):

    for year in weather["Date"].dt.year.unique():
        mask = weather["Date"].between(f"{year}-04-01", f"{year}-09-30")

        rainy_days = weather.index[mask & (weather["Precipitation"] > 0)]

        if len(rainy_days) < 2:
            continue

        original_total = weather.loc[rainy_days, "Precipitation"].sum()

        retained_days = rainy_days[::2]

        retained_total = weather.loc[retained_days, "Precipitation"].sum()

        weather.loc[rainy_days.difference(retained_days), "Precipitation"] = 0

        weather.loc[retained_days, "Precipitation"] *= original_total / retained_total

        assert np.isclose(weather.loc[mask, "Precipitation"].sum(), original_total)

    return weather


def generate_shifted_weather(region, scenario):

    weather = prepare_region_weather(region)

    config = SCENARIOS[scenario]

    weather["MinTemp"] += config["temperature"]
    weather["MaxTemp"] += config["temperature"]

    weather["Precipitation"] *= config["precipitation"]

    if config.get("heatwave", False):
        weather = apply_heatwave(weather)

    if config.get("dry_spell", False):
        weather = apply_dry_spell(weather)

    if config.get("redistribution", False):
        weather = redistribute_rainfall(weather)

    weather["ReferenceET"] = calculate_et0(weather, REGION_LATITUDES[region])

    assert (weather["MinTemp"] <= weather["MaxTemp"]).all()

    assert (weather["Precipitation"] >= 0).all()

    return weather


if __name__ == "__main__":
    results = []

    for region in ["california", "nebraska", "texas"]:
        for scenario in SCENARIOS:
            weather = generate_shifted_weather(region, scenario)

            simulation = simulate_maize(
                region=region, year=2020, irrigation_target=30, weather=weather
            )

            seasonal = simulation["seasonal"].iloc[0]

            results.append(
                {
                    "Region": region,
                    "Scenario": scenario,
                    "Yield": seasonal["Dry yield (tonne/ha)"],
                    "Irrigation": seasonal["Seasonal irrigation (mm)"],
                }
            )

    results = pd.DataFrame(results)

    print("\nEXPANDED CLIMATE STRESS TESTS\n")

    print(results.to_string(index=False))
