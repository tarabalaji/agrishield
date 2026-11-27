import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from climate_shift import SCENARIOS
from seasonal_models import MODULES

FROZEN = Path("frozen_agrishield")
OUTPUT = Path("independent_test")

OUTPUT.mkdir(exist_ok=True)

protocol_path = OUTPUT / "test_protocol.json"

assert not protocol_path.exists(), "Independent protocol already exists."

# Verify frozen architecture integrity.

with open(FROZEN / "manifest.json") as file:
    manifest = json.load(file)

for filename, expected_hash in manifest.items():
    path = FROZEN / filename

    actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()

    assert actual_hash == expected_hash, f"Frozen file modified: {filename}"

print("Frozen architecture integrity: PASSED")

LOCATIONS = {
    "bakersfield": {
        "latitude": 35.3733,
        "longitude": -119.0187,
        "region": "california",
        "region_code": 0,
    },
    "modesto": {
        "latitude": 37.6391,
        "longitude": -120.9969,
        "region": "california",
        "region_code": 0,
    },
    "kearney": {
        "latitude": 40.6993,
        "longitude": -99.0817,
        "region": "nebraska",
        "region_code": 1,
    },
    "norfolk": {
        "latitude": 42.0327,
        "longitude": -97.4138,
        "region": "nebraska",
        "region_code": 1,
    },
    "plainview": {
        "latitude": 34.1848,
        "longitude": -101.7068,
        "region": "texas",
        "region_code": 2,
    },
    "amarillo": {
        "latitude": 35.2220,
        "longitude": -101.8313,
        "region": "texas",
        "region_code": 2,
    },
}

YEARS = list(range(2022, 2026))

IRRIGATION_TARGETS = list(range(0, 101, 10))

# Determine global baseline configurations
# exclusively from development results.

development = pd.read_csv("results_v2/adaptive_training.csv", keep_default_na=False)

shifted = development[development["Scenario"] != "historical"]

clustered = shifted.groupby(["Configuration", "Region", "Year"])[
    "RegretImprovement"
].mean()

rankings = (
    clustered.groupby("Configuration").agg(["mean", "std", "count"]).reset_index()
)

rankings["Uncertainty"] = rankings["std"].fillna(0) / rankings["count"].pow(0.5)

rankings["Score"] = rankings["mean"] - 0.5 * rankings["Uncertainty"]

rankings["RepairCount"] = rankings["Configuration"].apply(
    lambda x: 0 if x == "None" else len(x.split("|"))
)

rankings = rankings.sort_values(
    ["Score", "RepairCount", "Configuration"], ascending=[False, True, True]
)

binary = rankings[
    rankings["Configuration"].apply(
        lambda x: x == "None" or all(part.endswith(":1.00") for part in x.split("|"))
    )
]

global_binary = binary.iloc[0]["Configuration"]

global_partial = rankings.iloc[0]["Configuration"]

# Freeze greedy baseline.

mean_improvements = shifted.groupby("Configuration")["RegretImprovement"].mean()


def configuration_name(modules):

    if not modules:
        return "None"

    return "|".join(f"{module}:1.00" for module in MODULES if module in modules)


selected_modules = []
current_improvement = 0.0

for _ in range(2):
    candidates = []

    for module in MODULES:
        if module in selected_modules:
            continue

        name = configuration_name(selected_modules + [module])

        candidates.append((mean_improvements[name], module))

    best_improvement, best_module = max(candidates)

    if best_improvement <= current_improvement:
        break

    selected_modules.append(best_module)

    current_improvement = best_improvement

greedy = configuration_name(selected_modules)

# Freeze error-driven baseline.

import joblib

from baselines import error_driven_selection

base_model = joblib.load(FROZEN / "base_model.joblib")

repair_training = pd.read_csv("data/expanded_development_standardized.csv")

historical = pd.read_csv("data/seasonal_features.csv")

historical_training = historical[historical["Year"].between(2016, 2021)]

error_modules = error_driven_selection(
    base_model, historical_training, repair_training, budget=2
)

if isinstance(error_modules, tuple):
    error_modules = error_modules[0]

error_driven = configuration_name(error_modules)

# Enumerate random baseline configurations.

from itertools import combinations

random_pairs = [configuration_name(pair) for pair in combinations(MODULES, 2)]

BASELINES = {
    "Static": "None",
    "Random": random_pairs,
    "Error-driven": error_driven,
    "Greedy": greedy,
    "Global Binary BCDR": global_binary,
    "Global Partial BCDR": global_partial,
    "Soil Moisture Only": "soil_moisture:1.00",
    "Full Retraining": {
        "historical_training_years": [2000, 2015],
        "shifted_training_years": [2016, 2021],
        "use_frozen_base_hyperparameters": True,
    },
    "Adaptive BCDR": {"use_frozen_repair_model": True, "use_frozen_selector": True},
}

protocol = {
    "project": "AgriShield",
    "version": "2.0",
    "timestamp": datetime.now(UTC).isoformat(),
    "locations": LOCATIONS,
    "years": YEARS,
    "scenarios": SCENARIOS,
    "irrigation_targets": IRRIGATION_TARGETS,
    "simulation_settings": {
        "crop": "Maize",
        "soil": "Loam",
        "planting_date": "04/15",
        "initial_water_content": "FC",
        "simulation_start": "04/01",
        "simulation_end": "11/30",
    },
    "objective": {
        "yield_reference": 15.0,
        "water_reference": 1000.0,
        "water_weight": 0.5,
    },
    "baselines": BASELINES,
    "primary_metric": "Mean decision regret",
    "primary_comparison": "Adaptive BCDR vs Static",
    "secondary_comparisons": [
        name for name in BASELINES if name not in ["Adaptive BCDR", "Static"]
    ],
    "statistical_analysis": {
        "paired_comparisons": True,
        "bootstrap_cluster": "Location-Year",
        "bootstrap_iterations": 10000,
        "confidence_level": 0.95,
        "random_seed": 42,
    },
    "rules": [
        "No tuning using independent test outcomes.",
        "Report every test location and scenario.",
        "Verify weather grid separation before simulation.",
        "Use identical irrigation objectives for all methods.",
        "Do not exclude locations based on model performance.",
        "Report historical and shifted performance separately.",
    ],
}

with open(protocol_path, "w") as file:
    json.dump(protocol, file, indent=4)

rankings.to_csv(OUTPUT / "frozen_baseline_rankings.csv", index=False)

print("\nINDEPENDENT TEST PROTOCOL")

print("\nLocations:", len(LOCATIONS))
print("Years:", len(YEARS))
print("Scenarios:", len(SCENARIOS))
print("Irrigation strategies:", len(IRRIGATION_TARGETS))

contexts = len(LOCATIONS) * len(YEARS) * len(SCENARIOS)

print("Decision contexts:", contexts)

print("Planned simulations:", contexts * len(IRRIGATION_TARGETS))

print("\nFROZEN BASELINE CONFIGURATIONS")

print(json.dumps(BASELINES, indent=4))

print("\nProtocol saved:", protocol_path)

print("\nINDEPENDENT PROTOCOL COMPLETE")
