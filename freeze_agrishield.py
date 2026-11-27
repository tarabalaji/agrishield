import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd

from adaptive_bcdr import AdaptiveBCDR
from adaptive_selector import AdaptiveSelector
from seasonal_models import MODULES, SeasonalAgriShield

FREEZE_DIR = Path("frozen_agrishield")
FREEZE_DIR.mkdir(exist_ok=False)

RESULTS = Path("results_v2")

development = pd.read_csv("data/expanded_development_standardized.csv")

selector_data = pd.read_csv(RESULTS / "adaptive_training.csv", keep_default_na=False)

with open(RESULTS / "best_selector_parameters.json") as file:
    parameters = json.load(file)

assert set(development["Year"]) == set(range(2016, 2022))

assert len(development) == 1584
assert len(selector_data) == 18306
assert parameters["historical_protection"] is False

# Load the finalized Bayesian base model.

base_model = SeasonalAgriShield()
base_model.load()

# Train residual repairs on all development data.

repair_model = AdaptiveBCDR(base_model)
repair_model.fit_repairs(development)

# Fit the finalized selector using out-of-fold data.

selector = AdaptiveSelector(**parameters)
selector.fit(selector_data)

# Freeze trained components.

joblib.dump(base_model, FREEZE_DIR / "base_model.joblib")

joblib.dump(repair_model, FREEZE_DIR / "repair_model.joblib")

joblib.dump(selector, FREEZE_DIR / "selector.joblib")

# Save base model hyperparameters.

base_parameters = {
    module: {target: model.get_params() for target, model in models.items()}
    for module, models in base_model.models.items()
}

# Preserve source code.

source_files = [
    "simulator.py",
    "climate_shift.py",
    "seasonal_features.py",
    "seasonal_models.py",
    "optimizer.py",
    "decision_evaluation.py",
    "bcdr.py",
    "baselines.py",
    "context_bcdr.py",
    "adaptive_bcdr.py",
    "adaptive_selector.py",
    "adaptive_training.py",
    "nested_adaptive_data.py",
    "optimize_selector.py",
    "compare_adaptive_methods.py",
    "freeze_agrishield.py",
]

source_dir = FREEZE_DIR / "source"
source_dir.mkdir(exist_ok=True)

for filename in source_files:
    shutil.copy2(filename, source_dir / filename)

# Preserve development results.

results_dir = FREEZE_DIR / "development_results"
results_dir.mkdir(exist_ok=True)

for filename in [
    "adaptive_training_summary.csv",
    "selector_optimization_summary.csv",
    "adaptive_comparison_summary.csv",
    "adaptive_comparison_decisions.csv",
    "adaptive_comparison_scenarios.csv",
]:
    shutil.copy2(RESULTS / filename, results_dir / filename)

# Record the experimental protocol.

protocol = {
    "project": "AgriShield",
    "algorithm": "Adaptive BCDR",
    "version": "2.0",
    "freeze_timestamp": datetime.now(UTC).isoformat(),
    "base_training_years": [2000, 2015],
    "base_validation_years": [2016, 2018],
    "adaptation_development_years": [2016, 2021],
    "development_simulations": 1584,
    "selector_training_evaluations": 18306,
    "modules": list(MODULES),
    "base_hyperparameters": base_parameters,
    "selector_hyperparameters": parameters,
    "repair_budget": 2,
    "repair_strengths": [0.25, 0.50, 0.75, 1.00],
    "candidate_configurations": 113,
    "objective": {
        "yield_reference": 15.0,
        "water_reference": 1000.0,
        "water_weight": 0.5,
    },
    "evaluation": {
        "primary_metric": "Mean decision regret",
        "secondary_metrics": [
            "Maximum decision regret",
            "Crop yield",
            "Seasonal irrigation",
            "Decision utility",
            "Historical regret",
            "Active repair count",
            "Adaptation runtime",
        ],
        "baselines": [
            "Static",
            "Random",
            "Error-driven",
            "Greedy",
            "Global Binary BCDR",
            "Global Partial BCDR",
            "Soil Moisture Only",
            "Full Retraining",
        ],
        "independent_test": {
            "geography": "Previously unseen locations",
            "years": [2022, 2025],
            "test_data_used_for_tuning": False,
            "historical_and_shifted_conditions": True,
        },
    },
    "limitations": [
        "Development years were used for model selection.",
        "The original 2022-2025 locations have already been evaluated.",
        "Independent geographic testing is required.",
        "Simulated outcomes are not field observations.",
        "Full-season weather is available during decision making.",
        "Repair count measures activated modules, not training cost.",
        "The residual models for all modules are fitted before selection.",
    ],
}

with open(FREEZE_DIR / "experimental_protocol.json", "w") as file:
    json.dump(protocol, file, indent=4)

# Record file fingerprints for reproducibility.

manifest = {}

for path in sorted(FREEZE_DIR.rglob("*")):
    if path.is_file():
        manifest[str(path.relative_to(FREEZE_DIR))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

with open(FREEZE_DIR / "manifest.json", "w") as file:
    json.dump(manifest, file, indent=4)

print("\nAGRISHIELD ARCHITECTURE FROZEN")

print("\nVersion: 2.0")
print("Development simulations:", len(development))
print("Selector evaluations:", len(selector_data))
print("Candidate configurations:", len(selector.configurations))
print("Files fingerprinted:", len(manifest))

print("\nFINAL SELECTOR PARAMETERS")

print(json.dumps(parameters, indent=4))

print("\nFrozen directory:", FREEZE_DIR)

print("\nARCHITECTURE FREEZE COMPLETE")
