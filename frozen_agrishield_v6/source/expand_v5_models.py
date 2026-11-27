import json
import time
from pathlib import Path

import joblib

from hybrid_controller_training import (
    DATASET,
    FOLDS,
    PAIR_FEATURES,
    REPAIR_FEATURES,
    build_pairs,
    fit_models,
)

OUTPUT = Path("results_v5")
NESTED = Path("results_v3/nested")

OUTPUT.mkdir(exist_ok=True)


def main():

    start = time.perf_counter()

    completed = 0
    skipped = 0
    model_fits = 0

    print("\nV5 FULL MODEL EXPANSION")

    print("Outer folds:", len(FOLDS))

    for fold in FOLDS:
        fold_start = time.perf_counter()

        fold_id = fold["FoldID"]

        print(f"\nOUTER FOLD: {fold_id}")

        repair_path = OUTPUT / f"{fold_id}_pairwise_repair.joblib"

        direct_path = OUTPUT / f"{fold_id}_direct_climate_only.joblib"

        if repair_path.exists() and direct_path.exists():
            print("Existing models found. Skipping.")

            skipped += 1

            continue

        base = joblib.load(NESTED / "repair_cache" / fold_id / "base_model.joblib")

        adaptation = DATASET.loc[fold["AdaptationTrainingRows"]].copy()

        validation = DATASET.loc[fold["ValidationRows"]].copy()

        base_training = DATASET.loc[fold["BaseTrainingRows"]].copy()

        group_column = "Year" if fold["Scheme"] == "temporal" else "Region"

        held_groups = set(validation[group_column])

        assert set(adaptation[group_column]).isdisjoint(held_groups)

        assert set(base_training[group_column]).isdisjoint(held_groups)

        training_pairs = build_pairs(adaptation, base, training=True)

        print("Adaptation rows:", len(adaptation))

        print("Training pairs:", len(training_pairs))

        repair_models, direct_models = fit_models(training_pairs)

        model_fits += 4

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

        if not repair_path.exists():
            joblib.dump(repair_bundle, repair_path)

        if not direct_path.exists():
            joblib.dump(direct_bundle, direct_path)

        completed += 1

        print("Repair models saved:", repair_path)

        print("Direct models saved:", direct_path)

        print("Runtime:", round(time.perf_counter() - fold_start, 2), "seconds")

    # Verify all required models exist.

    for fold in FOLDS:
        fold_id = fold["FoldID"]

        for suffix in ["pairwise_repair", "direct_climate_only"]:
            path = OUTPUT / f"{fold_id}_{suffix}.joblib"

            assert path.exists(), f"Missing model: {path}"

            bundle = joblib.load(path)

            assert set(bundle["models"]) == {"RF", "HGB"}

            expected_features = (
                REPAIR_FEATURES if suffix == "pairwise_repair" else PAIR_FEATURES
            )

            assert list(bundle["features"]) == expected_features

    metadata = {
        "TotalOuterFolds": len(FOLDS),
        "ExistingFoldsReused": skipped,
        "NewFoldsCompleted": completed,
        "NewModelFits": model_fits,
        "RuntimeSeconds": time.perf_counter() - start,
    }

    with open(OUTPUT / "expansion_metadata.json", "w") as file:
        json.dump(metadata, file, indent=2)

    print("\nMODEL EXPANSION SUMMARY")

    print(json.dumps(metadata, indent=2))

    print("\nAll model verification checks: PASSED")

    print("\nV5 MODEL EXPANSION COMPLETE")


if __name__ == "__main__":
    main()
