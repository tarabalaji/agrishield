from pathlib import Path

import pandas as pd

DATA_DIR = Path("data")

daily = pd.read_csv(DATA_DIR / "daily_simulations.csv", parse_dates=["Date"])

seasonal = pd.read_csv(DATA_DIR / "seasonal_simulations.csv")

# Validate dataset integrity
assert len(seasonal) == 858
assert seasonal["SimulationID"].is_unique

assert not daily.duplicated(["SimulationID", "Date"]).any()

assert set(daily["SimulationID"]) == set(seasonal["SimulationID"])

assert (daily["MinTemp"] <= daily["MaxTemp"]).all()
assert (daily["Precipitation"] >= 0).all()
assert (daily["ActualET"] >= 0).all()

assert daily["WaterStress"].dropna().between(0, 1).all()

print("All integrity checks passed.")

# Remove unused groundwater variable
daily = daily.drop(columns=["z_gw"])

# Sort chronologically within each simulation
daily = daily.sort_values(["SimulationID", "Date"]).reset_index(drop=True)

# Create lagged features
lag_columns = [
    "Wr",
    "ActualET",
    "WaterStress",
    "DryYield",
    "canopy_cover",
    "biomass",
    "z_root",
]

for col in lag_columns:
    daily[f"{col}_prev"] = daily.groupby("SimulationID")[col].shift(1)

# Calculate daily yield change
daily["YieldChange"] = daily["DryYield"] - daily["DryYield_prev"]

# Encode regions
daily["RegionCode"] = daily["Region"].map({"california": 0, "nebraska": 1, "texas": 2})


# Chronological dataset splits
def assign_split(year):
    if year <= 2015:
        return "train"
    elif year <= 2018:
        return "validation"
    elif year <= 2021:
        return "adaptation"
    else:
        return "test"


daily["Split"] = daily["Year"].map(assign_split)
seasonal["Split"] = seasonal["Year"].map(assign_split)

daily.to_csv(DATA_DIR / "prepared_daily.csv", index=False)

seasonal.to_csv(DATA_DIR / "prepared_seasonal.csv", index=False)

print("\nDaily dataset splits:")
print(daily["Split"].value_counts())

print("\nSeasonal dataset splits:")
print(seasonal["Split"].value_counts())

print("\nPrepared daily shape:", daily.shape)
print("Prepared seasonal shape:", seasonal.shape)

print("\nDataset preparation complete.")
