import json
import time

import pandas as pd

from bcdr import BCDR
from bcdr_selection import select_modules
from seasonal_models import SeasonalAgriShield

historical = pd.read_csv("data/seasonal_features.csv")

shifted = pd.read_csv("data/shifted_seasonal_features.csv")

historical_train = historical[historical["Split"] == "train"].copy()

repair_data = shifted[shifted["Year"].between(2019, 2020)].copy()

selection_data = shifted[shifted["Year"] == 2021].copy()

full_training_data = pd.concat([historical_train, repair_data], ignore_index=True)

with open("results/fine_tuned_hyperparameters.json") as f:
    parameters = json.load(f)

base_model = SeasonalAgriShield()
base_model.load()

N_TRIALS = 5

records = []

for trial in range(N_TRIALS):
    print(f"\nBENCHMARK TRIAL {trial + 1}/{N_TRIALS}\n")

    bcdr = BCDR(base_model)

    start = time.perf_counter()

    bcdr.fit_repairs(repair_data)

    repair_time = time.perf_counter() - start

    start = time.perf_counter()

    selected, _ = select_modules(bcdr, selection_data, budget=2, beta=0.5)

    selection_time = time.perf_counter() - start

    bcdr_time = repair_time + selection_time

    full_model = SeasonalAgriShield(hyperparameters=parameters)

    start = time.perf_counter()

    full_model.train(full_training_data)

    full_time = time.perf_counter() - start

    records.append(
        {
            "Trial": trial + 1,
            "RepairTime": repair_time,
            "SelectionTime": selection_time,
            "BCDRTime": bcdr_time,
            "FullRetrainingTime": full_time,
            "Speedup": full_time / bcdr_time,
            "TimeReductionPercent": (1 - bcdr_time / full_time) * 100,
        }
    )

results = pd.DataFrame(records)

print("\nBENCHMARK RESULTS\n")
print(results.to_string(index=False))

print("\nMEAN AND STANDARD DEVIATION\n")

for column in results.columns:
    if column == "Trial":
        continue

    print(f"{column}: {results[column].mean():.6f} +/- {results[column].std():.6f}")

results.to_csv("results/efficiency_benchmark.csv", index=False)
