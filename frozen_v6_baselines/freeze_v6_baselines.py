import ast
import hashlib
import json
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.model_selection import (
    GroupKFold,
    cross_val_predict,
)

from hybrid_controller_training import (
    PAIR_FEATURES,
    build_pairs,
    create_models,
)
from seasonal_models import BASE_FEATURES, MODULES

ROOT = Path("frozen_agrishield_v6")
OUTPUT = Path("frozen_v6_baselines")

YIELD = "Dry yield (tonne/ha)"
WATER = "Seasonal irrigation (mm)"

GROUPS = ["Region", "Year", "Scenario"]

DATASET_PATH = Path("results_v3/nested/indexed_development_data.csv")

with open(ROOT / "development_evidence/fine_tuned_hyperparameters.json") as file:
    base_parameters = json.load(file)

with open(ROOT / "development_evidence/temporal_feature_names.json") as file:
    TEMPORAL_FEATURES = json.load(file)

FEATURES = list(dict.fromkeys(BASE_FEATURES + TEMPORAL_FEATURES))


def sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)

    return digest.hexdigest()


def verify_v6_integrity():

    with open(ROOT / "manifest.json") as file:
        manifest = json.load(file)

    for filename, metadata in manifest["Artifacts"].items():
        path = ROOT / filename

        assert path.exists(), filename

        assert sha256(path) == metadata["SHA256"], (
            f"Frozen artifact changed: {filename}"
        )

    print("V6 frozen integrity: PASSED", f"({len(manifest['Artifacts'])} artifacts)")


def load_original_baseline_functions():

    source = ROOT / "source/nested_v3_baselines.py"

    assert source.exists()

    tree = ast.parse(source.read_text())

    required = {"utility", "constrain", "fit_modular", "fit_direct_models"}

    definitions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in required
    ]

    assert {node.name for node in definitions} == required

    module = ast.Module(body=definitions, type_ignores=[])

    namespace = {
        "__builtins__": __builtins__,
        "np": np,
        "pd": pd,
        "clone": clone,
        "GroupKFold": GroupKFold,
        "cross_val_predict": cross_val_predict,
        "GradientBoostingRegressor": GradientBoostingRegressor,
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor,
        "RandomForestRegressor": RandomForestRegressor,
        "BASE_FEATURES": BASE_FEATURES,
        "MODULES": MODULES,
        "TEMPORAL_FEATURES": TEMPORAL_FEATURES,
        "FEATURES": FEATURES,
        "base_parameters": base_parameters,
        "YIELD": YIELD,
        "WATER": WATER,
    }

    exec(compile(module, str(source), "exec"), namespace, namespace)

    return (namespace["fit_modular"], namespace["fit_direct_models"])


def fit_marginal_only(training, base):

    pairs = build_pairs(training, base, training=True)

    assert len(pairs) == 29370

    X = pairs[PAIR_FEATURES]

    y = pairs["ActualDeltaUtility"]

    # Original V3 marginal-model weighting.

    weights = (
        1.0
        + 2.0 * (pairs["TargetDifference"] == 10).astype(float)
        + 2.0 * (y.abs() <= 0.02).astype(float)
    )

    models = create_models()

    for name, model in models.items():
        model.fit(X, y, sample_weight=weights)

        print(f"  Marginal-only {name} trained")

    return {
        "models": models,
        "features": PAIR_FEATURES,
        "objective": "ActualDeltaUtility",
        "weighting": ("1 + 2 * adjacent_target + 2 * abs(delta_utility) <= 0.02"),
        "training_pairs": len(pairs),
    }


def main():

    start = time.perf_counter()

    print("\nAGRISHIELD V6 BASELINE FREEZE")

    assert not (OUTPUT / "manifest.json").exists(), "Baselines already frozen."

    OUTPUT.mkdir(parents=True, exist_ok=True)

    verify_v6_integrity()

    with open(ROOT / "training_metadata.json") as file:
        training_metadata = json.load(file)

    assert sha256(DATASET_PATH) == (training_metadata["DevelopmentDatasetSHA256"])

    training = pd.read_csv(DATASET_PATH)

    assert len(training) == 5874

    assert training["Region"].nunique() == 9

    assert training["ContextID"].nunique() == 534

    assert not training.duplicated(GROUPS + ["IrrigationTarget"]).any()

    assert not training.isna().any().any()

    assert len(FEATURES) == 69

    assert len(PAIR_FEATURES) == 72

    print("\nBASELINE TRAINING DATA")

    print("Seasonal simulations:", len(training))

    print("Contexts:", training["ContextID"].nunique())

    print("Locations:", training["Region"].nunique())

    print("Standard features:", len(BASE_FEATURES))

    print("Temporal features:", len(FEATURES))

    fit_modular, fit_direct_models = load_original_baseline_functions()

    runtimes = {}

    # Baseline 1: Standard full retraining.

    print("\nSTANDARD FULL RETRAINING")

    stage_start = time.perf_counter()

    standard = fit_modular(training, group_column="Region", temporal=False)

    joblib.dump(standard, OUTPUT / "standard_full_retraining.joblib")

    runtimes["StandardFullRetraining"] = time.perf_counter() - stage_start

    # Baseline 2: Temporal-feature full retraining.

    print("\nTEMPORAL FULL RETRAINING")

    stage_start = time.perf_counter()

    temporal = fit_modular(training, group_column="Region", temporal=True)

    joblib.dump(temporal, OUTPUT / "temporal_full_retraining.joblib")

    runtimes["TemporalFullRetraining"] = time.perf_counter() - stage_start

    # Baselines 3 and 4: Direct utility prediction.

    print("\nDIRECT UTILITY MODELS")

    stage_start = time.perf_counter()

    direct = fit_direct_models(training)

    joblib.dump(direct, OUTPUT / "direct_utility_models.joblib")

    runtimes["DirectUtilityModels"] = time.perf_counter() - stage_start

    # Baseline 5: Original marginal-only ensemble.

    print("\nMARGINAL-ONLY ENSEMBLE")

    stage_start = time.perf_counter()

    base = joblib.load(ROOT / "base_model.joblib")

    marginal = fit_marginal_only(training, base)

    joblib.dump(marginal, OUTPUT / "marginal_only_models.joblib")

    runtimes["MarginalOnlyEnsemble"] = time.perf_counter() - stage_start

    # Verify all trained artifacts.

    print("\nVERIFYING BASELINE MODELS")

    for filename in [
        "standard_full_retraining.joblib",
        "temporal_full_retraining.joblib",
    ]:
        bundle = joblib.load(OUTPUT / filename)

        assert len(bundle["modules"]) == 4

        for module in bundle["modules"].values():
            for target in module.values():
                assert target["model"].n_features_in_ == len(target["features"])

    direct = joblib.load(OUTPUT / "direct_utility_models.joblib")

    marginal = joblib.load(OUTPUT / "marginal_only_models.joblib")

    assert set(direct["models"]) == {"rf", "hgb"}

    assert set(marginal["models"]) == {"RF", "HGB"}

    for model in direct["models"].values():
        assert model.n_features_in_ == 69

    for model in marginal["models"].values():
        assert model.n_features_in_ == 72

    print("All baseline model checks: PASSED")

    # Define every comparison before testing.

    specifications = {
        "Static": {"Source": "Frozen V6 base model", "TrainingRows": 528},
        "Standard Full Retraining": {
            "Artifact": "standard_full_retraining.joblib",
            "TrainingRows": 5874,
            "OOFGrouping": "Region",
            "TemporalFeatures": False,
        },
        "Temporal Full Retraining": {
            "Artifact": "temporal_full_retraining.joblib",
            "TrainingRows": 5874,
            "OOFGrouping": "Region",
            "TemporalFeatures": True,
        },
        "Direct Utility HGB": {
            "Artifact": "direct_utility_models.joblib",
            "Model": "hgb",
            "TrainingRows": 5874,
        },
        "Direct Utility Ensemble": {
            "Artifact": "direct_utility_models.joblib",
            "Models": ["rf", "hgb"],
            "Weights": [0.5, 0.5],
            "TrainingRows": 5874,
        },
        "Marginal-Only Ensemble": {
            "Artifact": "marginal_only_models.joblib",
            "Models": ["RF", "HGB"],
            "Weights": [0.5, 0.5],
            "TrainingRows": 5874,
            "TrainingPairs": 29370,
        },
        "Direct Climate Only": {
            "Source": "Frozen V6 decision ensembles",
            "RepairWeight": 0.0,
            "DirectWeight": 1.0,
        },
        "V5.2 Residual Repair": {
            "Source": "Frozen V6 decision ensembles",
            "RepairWeight": 1.0,
            "DirectWeight": 0.0,
        },
        "Fixed Repair25": {
            "Source": "Frozen V6 decision ensembles",
            "RepairWeight": 0.25,
            "DirectWeight": 0.75,
        },
        "Fixed Repair75": {
            "Source": "Frozen V6 decision ensembles",
            "RepairWeight": 0.75,
            "DirectWeight": 0.25,
        },
    }

    with open(ROOT / "independent_protocol.json") as file:
        protocol = json.load(file)

    assert set(specifications) == set(protocol["Baselines"])

    with open(OUTPUT / "baseline_specifications.json", "w") as file:
        json.dump(specifications, file, indent=2)

    metadata = {
        "Version": "V6",
        "BaselineCount": len(specifications),
        "TotalMethodsIncludingV6": (len(specifications) + 1),
        "DevelopmentRows": len(training),
        "DevelopmentContexts": 534,
        "DevelopmentLocations": 9,
        "NewTrainedRegressors": 14,
        "MarginalTrainingPairs": 29370,
        "FullRetrainingOOFGrouping": "Region",
        "DevelopmentDatasetSHA256": sha256(DATASET_PATH),
        "V6ManifestSHA256": sha256(ROOT / "manifest.json"),
        "FreezeTimestampUTC": datetime.now(UTC).isoformat(),
        "TrainingRuntimesSeconds": runtimes,
        "TotalRuntimeSeconds": (time.perf_counter() - start),
        "IndependentValidationPerformed": False,
    }

    with open(OUTPUT / "training_metadata.json", "w") as file:
        json.dump(metadata, file, indent=2)

    shutil.copy2(Path(__file__), OUTPUT / "freeze_v6_baselines.py")

    # Preserve the exact original baseline implementation.

    shutil.copy2(
        ROOT / "source/nested_v3_baselines.py", OUTPUT / "original_baseline_source.py"
    )

    artifacts = sorted(
        path
        for path in OUTPUT.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    )

    manifest = {
        "Version": "V6",
        "ArtifactCount": len(artifacts),
        "V6ManifestSHA256": sha256(ROOT / "manifest.json"),
        "Artifacts": {
            str(path.relative_to(OUTPUT)): {
                "SHA256": sha256(path),
                "Bytes": path.stat().st_size,
            }
            for path in artifacts
        },
    }

    with open(OUTPUT / "manifest.json", "w") as file:
        json.dump(manifest, file, indent=2)

    for filename, information in manifest["Artifacts"].items():
        assert sha256(OUTPUT / filename) == information["SHA256"]

    verify_v6_integrity()

    print("\nBASELINE FREEZE SUMMARY")

    print(json.dumps(metadata, indent=2))

    print("\nFrozen baseline artifacts:", len(artifacts))

    print("Baseline integrity: PASSED")

    print("\nALL V6 BASELINES FORMALLY FROZEN")


if __name__ == "__main__":
    main()
