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
from scipy.stats import kendalltau, spearmanr

ROOT = Path("empirical_validation")
PREPARED = ROOT / "prepared"
import os

INITIAL_WATER = float(os.environ.get("INITIAL_WATER", "50"))

OUT = ROOT / f"results_sensitivity_{INITIAL_WATER:g}"
OUT.mkdir(parents=True, exist_ok=True)

PLANTING_DATES = {
    2008: "05/12",
    2009: "05/11",
    2010: "05/11",
    2011: "05/03",
}

weather = pd.read_csv(
    PREPARED / "empirical_weather.csv",
    parse_dates=["Date"],
)

daily = pd.read_csv(
    PREPARED / "empirical_daily.csv",
    parse_dates=["Date"],
)

observed = pd.read_csv(PREPARED / "empirical_seasonal.csv")

assert len(observed) == 24

records = []


def simulate_field_treatment(year, treatment):
    w = weather[weather["Year"] == year].copy()

    w["ReferenceET"] = w["MeasuredReferenceET"]

    assert w["ReferenceET"].notna().all()

    # AquaCrop requires positive reference ET.
    w["ReferenceET"] = w["ReferenceET"].clip(lower=0.1)

    w = w[
        [
            "MinTemp",
            "MaxTemp",
            "Precipitation",
            "ReferenceET",
            "Date",
        ]
    ].reset_index(drop=True)

    treatment_daily = daily[
        (daily["Year"] == year) & (daily["Treatment"] == treatment)
    ].copy()

    # Prefer recorded field precipitation where available.
    field_rain = treatment_daily.set_index("Date")["FieldPrecipitation"]

    mapped_rain = w["Date"].map(field_rain)

    w["Precipitation"] = mapped_rain.fillna(w["Precipitation"])

    assert (w["Precipitation"] >= 0).all()

    schedule = treatment_daily[treatment_daily["Irrigation"] > 0][
        ["Date", "Irrigation"]
    ].copy()

    schedule = schedule.rename(columns={"Irrigation": "Depth"})

    schedule["Depth"] = schedule["Depth"].astype(float)

    schedule = schedule.sort_values("Date")

    soil = Soil(
        "SandyLoam",
        dz=[0.1] * 18,
    )

    crop = Crop(
        "Maize",
        planting_date=PLANTING_DATES[year],
    )

    initial_water = InitialWaterContent(
        wc_type="Pct",
        value=[INITIAL_WATER],
    )

    irrigation = IrrigationManagement(
        irrigation_method=3,
        Schedule=schedule,
        MaxIrr=100.0,
        AppEff=100.0,
    )

    model = AquaCropModel(
        sim_start_time=f"{year}/04/01",
        sim_end_time=f"{year}/11/30",
        weather_df=w,
        soil=soil,
        crop=crop,
        initial_water_content=initial_water,
        irrigation_management=irrigation,
    )

    model.run_model(till_termination=True)

    seasonal = model.get_simulation_results()

    assert len(seasonal) == 1, f"Unexpected seasonal results: {year}, T{treatment}"

    result = seasonal.iloc[0]

    simulated_yield = float(result["Dry yield (tonne/ha)"])

    simulated_water = float(result["Seasonal irrigation (mm)"])

    return simulated_yield, simulated_water


print("STARTING EMPIRICAL SIMULATIONS")

for _, row in observed.iterrows():
    year = int(row["Year"])
    treatment = int(row["Treatment"])

    simulated_yield, simulated_water = simulate_field_treatment(year, treatment)

    observed_yield = float(row["ObservedYield"])
    observed_water = float(row["ObservedIrrigation"])

    simulated_utility = simulated_yield / 15 - 0.5 * simulated_water / 1000

    records.append(
        {
            "Year": year,
            "Treatment": treatment,
            "ObservedYield": observed_yield,
            "SimulatedYield": simulated_yield,
            "ObservedIrrigation": observed_water,
            "SimulatedIrrigation": simulated_water,
            "ObservedUtility": row["ObservedUtility"],
            "SimulatedUtility": simulated_utility,
            "YieldError": simulated_yield - observed_yield,
            "IrrigationError": simulated_water - observed_water,
        }
    )

    print(
        f"{year} T{treatment}: "
        f"Observed={observed_yield:.3f} | "
        f"Simulated={simulated_yield:.3f} | "
        f"Observed water={observed_water:.2f} | "
        f"Simulated water={simulated_water:.2f}"
    )


results = pd.DataFrame(records)

assert len(results) == 24

results.to_csv(
    OUT / "empirical_simulation_results.csv",
    index=False,
)


def calculate_metrics(df):
    actual = df["ObservedYield"].to_numpy()
    predicted = df["SimulatedYield"].to_numpy()

    error = predicted - actual

    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error**2))
    bias = np.mean(error)

    denominator = np.sum((actual - actual.mean()) ** 2)

    r2 = 1 - np.sum(error**2) / denominator if denominator > 0 else np.nan

    return {
        "Samples": len(df),
        "MAE": mae,
        "RMSE": rmse,
        "Bias": bias,
        "R2": r2,
        "SpearmanYield": spearmanr(actual, predicted).statistic,
        "SpearmanUtility": spearmanr(
            df["ObservedUtility"],
            df["SimulatedUtility"],
        ).statistic,
        "KendallUtility": kendalltau(
            df["ObservedUtility"],
            df["SimulatedUtility"],
        ).statistic,
        "IrrigationMAE": np.mean(np.abs(df["IrrigationError"])),
    }


metrics = [
    {
        "Group": "Overall",
        **calculate_metrics(results),
    }
]

decision_records = []

for year, group in results.groupby("Year"):
    metrics.append(
        {
            "Group": str(year),
            **calculate_metrics(group),
        }
    )

    observed_best = group.loc[group["ObservedUtility"].idxmax()]

    simulated_best = group.loc[group["SimulatedUtility"].idxmax()]

    full_irrigation = group[group["Treatment"] == 1].iloc[0]

    decision_records.append(
        {
            "Year": year,
            "ObservedOptimalTreatment": int(observed_best["Treatment"]),
            "SimulatedOptimalTreatment": int(simulated_best["Treatment"]),
            "ExactMatch": (observed_best["Treatment"] == simulated_best["Treatment"]),
            "ObservedOptimalUtility": observed_best["ObservedUtility"],
            "SelectedObservedUtility": simulated_best["ObservedUtility"],
            "DecisionRegret": (
                observed_best["ObservedUtility"] - simulated_best["ObservedUtility"]
            ),
            "FullIrrigationRegret": (
                observed_best["ObservedUtility"] - full_irrigation["ObservedUtility"]
            ),
        }
    )

metrics = pd.DataFrame(metrics)

decisions = pd.DataFrame(decision_records)

metrics.to_csv(
    OUT / "empirical_metrics.csv",
    index=False,
)

decisions.to_csv(
    OUT / "empirical_decision_results.csv",
    index=False,
)

print("\nEMPIRICAL SIMULATION METRICS")
print(metrics.to_string(index=False))

print("\nEMPIRICAL TREATMENT SELECTION")
print(decisions.to_string(index=False))

print(
    "\nExact treatment matches:",
    int(decisions["ExactMatch"].sum()),
    "/",
    len(decisions),
)

print(
    "Mean simulated-selection regret:",
    decisions["DecisionRegret"].mean(),
)

print(
    "Mean full-irrigation regret:",
    decisions["FullIrrigationRegret"].mean(),
)

print(
    "\nMaximum absolute irrigation discrepancy:",
    results["IrrigationError"].abs().max(),
)

print("\nEMPIRICAL EVALUATION COMPLETE")
