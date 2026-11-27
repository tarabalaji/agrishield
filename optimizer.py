import pandas as pd

YIELD_REF = 15.0
WATER_REF = 1000.0
WATER_WEIGHT = 0.5


def calculate_utility(yield_value, water, water_weight=WATER_WEIGHT):

    return yield_value / YIELD_REF - water_weight * water / WATER_REF


def calculate_regret(optimal_utility, selected_utility):

    return optimal_utility - selected_utility


def find_optimal_strategy(data):

    data = data.copy()

    data["Utility"] = calculate_utility(
        data["Dry yield (tonne/ha)"], data["Seasonal irrigation (mm)"]
    )

    return data.loc[data["Utility"].idxmax()]


if __name__ == "__main__":
    data = pd.read_csv("data/prepared_seasonal.csv")

    validation = data[data["Split"] == "validation"]

    results = []

    for (region, year), group in validation.groupby(["Region", "Year"]):
        optimal = find_optimal_strategy(group)

        results.append(
            {
                "Region": region,
                "Year": year,
                "OptimalTarget": optimal["IrrigationTarget"],
                "Yield": optimal["Dry yield (tonne/ha)"],
                "Water": optimal["Seasonal irrigation (mm)"],
                "Utility": optimal["Utility"],
            }
        )

    results = pd.DataFrame(results)

    print("\nOPTIMAL IRRIGATION STRATEGIES\n")
    print(results.to_string(index=False))
