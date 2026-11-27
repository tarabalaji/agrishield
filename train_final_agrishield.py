import hashlib
import json
import time
from pathlib import Path

import joblib

from hybrid_controller_training import (
    BASE_PARAMETERS,
    DATASET,
    PAIR_FEATURES,
    REPAIR_FEATURES,
    build_pairs,
    fit_models,
)
from seasonal_models import SeasonalAgriShield

OUTPUT = Path("frozen_agrishield_v6")

OUTPUT.mkdir(parents=True, exist_ok=True)

GROUPS = ["Region", "Year", "Scenario"]

REPAIR_WEIGHT = 0.5
DIRECT_WEIGHT = 0.5
WATER_WEIGHT = 0.5


def calculate_hash(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            sha256.update(block)

    return sha256.hexdigest()


def main():

    start = time.perf_counter()

    print("\nAGRISHIELD V6 FINAL MODEL TRAINING")

    data = DATASET.copy()

    assert len(data) == 5874

    assert not data.duplicated(GROUPS + ["IrrigationTarget"]).any()

    # Preserve the original historical base model.

    base_mask = (
        (data["Year"] <= 2015)
        & (data["Scenario"] == "historical")
        & (data["Source"] == "Original Historical")
    )

    base_training = data[base_mask].copy()

    adaptation = data[~base_mask].copy()

    assert len(base_training) == 528
    assert len(adaptation) == 5346

    assert set(base_training["RowID"]).isdisjoint(set(adaptation["RowID"]))

    assert len(data[GROUPS].drop_duplicates()) == 534

    assert len(adaptation[GROUPS].drop_duplicates()) == 486

    print("\nTRAINING DATA")

    print("Total seasonal simulations:", len(data))

    print("Historical base rows:", len(base_training))

    print("Adaptation rows:", len(adaptation))

    print("Adaptation contexts:", len(adaptation[GROUPS].drop_duplicates()))

    print("Development locations:", data["Region"].nunique())

    print("Development year range:", data["Year"].min(), "-", data["Year"].max())

    # Train the historical agricultural model.

    print("\nTRAINING HISTORICAL BASE MODEL")

    base_start = time.perf_counter()

    base = SeasonalAgriShield(hyperparameters=BASE_PARAMETERS)

    base.train(base_training)

    base_runtime = time.perf_counter() - base_start

    base_path = OUTPUT / "base_model.joblib"

    joblib.dump(base, base_path)

    print("Base model saved:", base_path)

    print("Base training runtime:", round(base_runtime, 4), "seconds")

    # Generate decision-level pairwise examples.

    print("\nGENERATING PAIRWISE TRAINING DATA")

    pair_start = time.perf_counter()

    training_pairs = build_pairs(adaptation, base, training=True)

    assert len(training_pairs) == 26730

    assert len(PAIR_FEATURES) == 72

    assert len(REPAIR_FEATURES) == 93

    assert not training_pairs[REPAIR_FEATURES].isna().any().any()

    assert (
        not training_pairs[["ActualDeltaUtility", "ResidualDelta"]].isna().any().any()
    )

    pair_runtime = time.perf_counter() - pair_start

    print("Pairwise training examples:", len(training_pairs))

    print("Residual features:", len(REPAIR_FEATURES))

    print("Direct features:", len(PAIR_FEATURES))

    print("Pair generation runtime:", round(pair_runtime, 4), "seconds")

    # Train the final residual and direct ensembles.

    print("\nTRAINING FINAL DECISION MODELS")

    repair_start = time.perf_counter()

    repair_models, direct_models = fit_models(training_pairs)

    repair_runtime = time.perf_counter() - repair_start

    assert set(repair_models) == {"RF", "HGB"}

    assert set(direct_models) == {"RF", "HGB"}

    repair_bundle = {
        "models": repair_models,
        "features": REPAIR_FEATURES,
        "objective": "ResidualDelta",
        "weighted": True,
    }

    direct_bundle = {
        "models": direct_models,
        "features": PAIR_FEATURES,
        "objective": "ActualDeltaUtility",
        "weighted": True,
    }

    repair_path = OUTPUT / "residual_repair.joblib"

    direct_path = OUTPUT / "direct_utility.joblib"

    joblib.dump(repair_bundle, repair_path)

    joblib.dump(direct_bundle, direct_path)

    print("Residual ensemble saved:", repair_path)

    print("Direct ensemble saved:", direct_path)

    print("Decision model training runtime:", round(repair_runtime, 4), "seconds")

    # Record the final architecture configuration.

    configuration = {
        "Project": "AgriShield",
        "Version": "V6",
        "Architecture": "Fixed Repair50",
        "RepairWeight": REPAIR_WEIGHT,
        "DirectWeight": DIRECT_WEIGHT,
        "WaterWeight": WATER_WEIGHT,
        "YieldReference": 15.0,
        "WaterReference": 1000.0,
        "IrrigationTargets": list(range(0, 101, 10)),
        "PairwiseComparisons": 55,
        "RepairFeatures": REPAIR_FEATURES,
        "DirectFeatures": PAIR_FEATURES,
        "BaseHyperparameters": BASE_PARAMETERS,
        "DecisionEnsemble": ["RF", "HGB"],
        "WeightedTraining": True,
        "AdaptiveControllerEnabled": False,
        "SelectionObjective": (
            "Mean temporal and geographic shifted regret "
            "+ mean positive historical degradation"
        ),
    }

    configuration_path = OUTPUT / "configuration.json"

    with open(configuration_path, "w") as file:
        json.dump(configuration, file, indent=2)

    # Record training provenance.

    metadata = {
        "Version": "V6",
        "TotalSeasonalSimulations": len(data),
        "BaseTrainingRows": len(base_training),
        "AdaptationRows": len(adaptation),
        "PairwiseTrainingExamples": len(training_pairs),
        "DevelopmentContexts": 534,
        "AdaptationContexts": 486,
        "DevelopmentLocations": sorted(data["Region"].unique().tolist()),
        "DevelopmentYears": sorted(int(year) for year in data["Year"].unique()),
        "BaseTrainingRuntimeSeconds": base_runtime,
        "PairGenerationRuntimeSeconds": pair_runtime,
        "DecisionTrainingRuntimeSeconds": repair_runtime,
        "TotalRuntimeSeconds": (time.perf_counter() - start),
        "DevelopmentDatasetSHA256": calculate_hash(
            Path("results_v3/nested/indexed_development_data.csv")
        ),
        "IndependentValidationPerformed": False,
    }

    with open(OUTPUT / "training_metadata.json", "w") as file:
        json.dump(metadata, file, indent=2)

    # Verify serialized model artifacts.

    print("\nVERIFYING FINAL MODEL ARTIFACTS")

    loaded_base = joblib.load(base_path)

    loaded_repair = joblib.load(repair_path)

    loaded_direct = joblib.load(direct_path)

    assert len(loaded_base.models) == 4

    assert len(loaded_repair["features"]) == 93

    assert len(loaded_direct["features"]) == 72

    for name in ["RF", "HGB"]:
        assert loaded_repair["models"][name].n_features_in_ == 93

        assert loaded_direct["models"][name].n_features_in_ == 72

    print("All model verification checks: PASSED")

    print("\nFINAL TRAINING SUMMARY")

    print(json.dumps(metadata, indent=2))

    print("\nAGRISHIELD V6 MODEL TRAINING COMPLETE")


if __name__ == "__main__":
    main()
