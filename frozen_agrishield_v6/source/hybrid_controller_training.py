import json
import time
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from seasonal_models import MODULES, SeasonalAgriShield

OUTPUT = Path("results_v5/controller")
OUTPUT.mkdir(parents=True, exist_ok=True)

NESTED = Path("results_v3/nested")

GROUPS = ["Region", "Year", "Scenario"]

YIELD = "Dry yield (tonne/ha)"
WATER = "Seasonal irrigation (mm)"

TARGETS = [target for config in MODULES.values() for target in config["targets"]]

PHYSICAL_FEATURES = ["MeanSoilWater", "TotalActualET", "MeanWaterStress", YIELD, WATER]

with open("results_v3/nested/outer_folds.json") as file:
    PILOT_FOLDS = [fold["FoldID"] for fold in json.load(file)]

# Reduced configuration space to limit
# controller complexity and overfitting.

CONFIGURATIONS = [
    ("Static", 0.0, 1.0),
    ("Direct", 0.0, 0.0),
    ("Repair", 1.0, 0.0),
    ("Repair25", 0.25, 0.0),
    ("Repair50", 0.50, 0.0),
    ("Repair75", 0.75, 0.0),
    ("Conservative25", 0.25, 0.25),
    ("Conservative50", 0.50, 0.25),
    ("Conservative75", 0.75, 0.25),
    ("StaticDirect", 0.0, 0.50),
    ("StaticRepair", 0.50, 0.50),
]

with open("results_v3/marginal_feature_names.json") as file:
    PAIR_FEATURES = json.load(file)

with open("results/fine_tuned_hyperparameters.json") as file:
    BASE_PARAMETERS = json.load(file)

with open(NESTED / "outer_folds.json") as file:
    FOLDS = json.load(file)

DATASET = pd.read_csv(NESTED / "indexed_development_data.csv").set_index(
    "RowID", drop=False
)

CLIMATE_FEATURES = [
    feature
    for feature in PAIR_FEATURES
    if feature not in ["TargetA", "TargetB", "TargetDifference", "TargetMidpoint"]
]

ADDITIONAL_FEATURES = [
    "BaseUtilityA",
    "BaseUtilityB",
    "BaseDeltaUtility",
    "BaseGapA",
    "BaseGapB",
    "AbsoluteBaseDelta",
]

for i in range(len(PHYSICAL_FEATURES)):
    ADDITIONAL_FEATURES.extend(
        [f"PhysicalA_{i}", f"PhysicalB_{i}", f"PhysicalDelta_{i}"]
    )

REPAIR_FEATURES = list(dict.fromkeys(PAIR_FEATURES + ADDITIONAL_FEATURES))


def utility(data):

    return data[YIELD].to_numpy() / 15.0 - 0.5 * data[WATER].to_numpy() / 1000.0


def build_pairs(data, base, training=False):

    working = data.sort_values(GROUPS + ["IrrigationTarget"]).reset_index(drop=True)

    inputs = working.drop(columns=TARGETS, errors="ignore")

    predictions = base.predict(inputs)

    working["BaseUtility"] = utility(predictions)

    for i, column in enumerate(PHYSICAL_FEATURES):
        working[f"Physical_{i}"] = predictions[column].to_numpy()

    if training:
        working["ActualUtility"] = utility(working)

    records = []

    for keys, group in working.groupby(GROUPS, sort=False):
        group = group.reset_index(drop=True)

        assert len(group) == 11

        assert set(group["IrrigationTarget"]) == set(range(0, 101, 10))

        context = group.iloc[0]

        base_best = group["BaseUtility"].max()

        if training:
            actual_best = group["ActualUtility"].max()

        for i, j in combinations(range(11), 2):
            a = group.iloc[i]
            b = group.iloc[j]

            target_a = a["IrrigationTarget"]
            target_b = b["IrrigationTarget"]

            base_delta = b["BaseUtility"] - a["BaseUtility"]

            record = {
                "Region": keys[0],
                "Year": keys[1],
                "Scenario": keys[2],
                "TargetA": target_a,
                "TargetB": target_b,
                "TargetDifference": target_b - target_a,
                "TargetMidpoint": (target_a + target_b) / 2,
                "BaseUtilityA": a["BaseUtility"],
                "BaseUtilityB": b["BaseUtility"],
                "BaseDeltaUtility": base_delta,
                "BaseGapA": base_best - a["BaseUtility"],
                "BaseGapB": base_best - b["BaseUtility"],
                "AbsoluteBaseDelta": abs(base_delta),
            }

            for feature in PAIR_FEATURES:
                if feature not in record:
                    record[feature] = context[feature]

            for k in range(len(PHYSICAL_FEATURES)):
                value_a = a[f"Physical_{k}"]
                value_b = b[f"Physical_{k}"]

                record[f"PhysicalA_{k}"] = value_a

                record[f"PhysicalB_{k}"] = value_b

                record[f"PhysicalDelta_{k}"] = value_b - value_a

            if training:
                actual_delta = b["ActualUtility"] - a["ActualUtility"]

                record["ActualDeltaUtility"] = actual_delta

                record["ResidualDelta"] = actual_delta - base_delta

                record["ActualGapA"] = actual_best - a["ActualUtility"]

                record["ActualGapB"] = actual_best - b["ActualUtility"]

            records.append(record)

    pairs = pd.DataFrame(records)

    assert len(pairs) == (working.groupby(GROUPS).ngroups * 55)

    assert not pairs[REPAIR_FEATURES].isna().any().any()

    return pairs


def calculate_weights(training):

    adjacent = (training["TargetDifference"] == 10).astype(float)

    near_tie = np.exp(-training["ActualDeltaUtility"].abs() / 0.02)

    near_optimal = np.exp(-training[["ActualGapA", "ActualGapB"]].max(axis=1) / 0.03)

    return 1.0 + 2.0 * adjacent + 3.0 * near_tie + 4.0 * near_optimal


def create_models():

    return {
        "RF": RandomForestRegressor(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=5,
            max_features=0.7,
            random_state=42,
            n_jobs=-1,
        ),
        "HGB": HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=42,
            early_stopping=False,
        ),
    }


def fit_models(training):

    weights = calculate_weights(training)

    repair_models = create_models()
    direct_models = create_models()

    for model in repair_models.values():
        model.fit(
            training[REPAIR_FEATURES], training["ResidualDelta"], sample_weight=weights
        )

    for model in direct_models.values():
        model.fit(
            training[PAIR_FEATURES],
            training["ActualDeltaUtility"],
            sample_weight=weights,
        )

    return repair_models, direct_models


def pairwise_scores(group, column):

    matrix = np.zeros((11, 11))

    for row in group.itertuples(index=False):
        i = int(row.TargetA / 10)
        j = int(row.TargetB / 10)

        delta = getattr(row, column)

        matrix[i, j] = delta
        matrix[j, i] = -delta

    return matrix.mean(axis=0)


def confidence(scores):

    ordered = np.sort(scores)

    return ordered[-1] - ordered[-2]


def recommended_target(scores):

    return int(np.argmax(scores) * 10)


def rms(values):

    return float(np.sqrt(np.mean(np.square(values))))


def prepare_shift_reference(training):

    contexts = training.groupby(GROUPS, as_index=False).first()

    scaler = StandardScaler()

    transformed = scaler.fit_transform(contexts[CLIMATE_FEATURES])

    return scaler, transformed


def distribution_distance(context, scaler, reference):

    frame = pd.DataFrame([context[CLIMATE_FEATURES]])

    transformed = scaler.transform(frame)[0]

    distances = np.sqrt(np.mean((reference - transformed) ** 2, axis=1))

    k = min(5, len(distances))

    nearest = np.sort(distances)[:k]

    return {
        "NearestClimateDistance": float(distances.min()),
        "MeanFiveClimateDistance": float(nearest.mean()),
        "MeanClimateDistance": float(distances.mean()),
        "ClimateMagnitude": rms(transformed),
    }


def generate_controller_data(
    validation, pairs, repair_models, direct_models, scaler, reference, fold, inner_fold
):

    pairs = pairs.copy()

    pairs["StaticDelta"] = pairs["BaseDeltaUtility"]

    pairs["RepairRFDelta"] = pairs["BaseDeltaUtility"] + repair_models["RF"].predict(
        pairs[REPAIR_FEATURES]
    )

    pairs["RepairHGBDelta"] = pairs["BaseDeltaUtility"] + repair_models["HGB"].predict(
        pairs[REPAIR_FEATURES]
    )

    pairs["DirectRFDelta"] = direct_models["RF"].predict(pairs[PAIR_FEATURES])

    pairs["DirectHGBDelta"] = direct_models["HGB"].predict(pairs[PAIR_FEATURES])

    pairs["RepairDelta"] = (pairs["RepairRFDelta"] + pairs["RepairHGBDelta"]) / 2

    pairs["DirectDelta"] = (pairs["DirectRFDelta"] + pairs["DirectHGBDelta"]) / 2

    actual_data = validation.copy()

    actual_data["ActualUtility"] = utility(actual_data)

    actual_groups = actual_data.groupby(GROUPS)

    context_records = []
    decision_records = []
    score_records = []

    for keys, group in pairs.groupby(GROUPS, sort=False):
        context = group.iloc[0]

        static = pairwise_scores(group, "StaticDelta")

        repair = pairwise_scores(group, "RepairDelta")

        direct = pairwise_scores(group, "DirectDelta")

        repair_rf = pairwise_scores(group, "RepairRFDelta")

        repair_hgb = pairwise_scores(group, "RepairHGBDelta")

        direct_rf = pairwise_scores(group, "DirectRFDelta")

        direct_hgb = pairwise_scores(group, "DirectHGBDelta")

        static_target = recommended_target(static)

        repair_target = recommended_target(repair)

        direct_target = recommended_target(direct)

        metadata = {
            "FoldID": fold["FoldID"],
            "Scheme": fold["Scheme"],
            "InnerFold": inner_fold,
            "Region": keys[0],
            "Year": keys[1],
            "Scenario": keys[2],
            "Condition": ("Historical" if keys[2] == "historical" else "Climate Shift"),
        }

        features = {feature: context[feature] for feature in CLIMATE_FEATURES}

        features.update(distribution_distance(context, scaler, reference))

        features.update(
            {
                "StaticTarget": static_target,
                "RepairTarget": repair_target,
                "DirectTarget": direct_target,
                "StaticConfidence": confidence(static),
                "RepairConfidence": confidence(repair),
                "DirectConfidence": confidence(direct),
                "RepairStaticDisagreement": abs(repair_target - static_target),
                "DirectStaticDisagreement": abs(direct_target - static_target),
                "RepairDirectDisagreement": abs(repair_target - direct_target),
                "RepairMagnitude": rms(repair - static),
                "DirectMagnitude": rms(direct - static),
                "ModelScoreDisagreement": rms(repair - direct),
                "RepairEnsembleDisagreement": rms(repair_rf - repair_hgb),
                "DirectEnsembleDisagreement": rms(direct_rf - direct_hgb),
                "RepairEnsembleTargetGap": abs(
                    recommended_target(repair_rf) - recommended_target(repair_hgb)
                ),
                "DirectEnsembleTargetGap": abs(
                    recommended_target(direct_rf) - recommended_target(direct_hgb)
                ),
                "RepairGainAtRepairTarget": repair[repair_target // 10]
                - repair[static_target // 10],
                "DirectGainAtDirectTarget": direct[direct_target // 10]
                - direct[static_target // 10],
                "AllModelsAgree": int(static_target == repair_target == direct_target),
            }
        )

        context_records.append({**metadata, **features})

        actual = actual_groups.get_group(keys).set_index("IrrigationTarget")

        optimal_utility = actual["ActualUtility"].max()

        static_regret = optimal_utility - actual.loc[static_target, "ActualUtility"]

        for target in range(0, 101, 10):
            i = target // 10

            score_records.append(
                {
                    **metadata,
                    "IrrigationTarget": target,
                    "StaticScore": static[i],
                    "RepairScore": repair[i],
                    "DirectScore": direct[i],
                    "ActualUtility": actual.loc[target, "ActualUtility"],
                }
            )

        for name, repair_weight, static_weight in CONFIGURATIONS:
            direct_weight = 1.0 - repair_weight - static_weight

            scores = (
                repair_weight * repair + static_weight * static + direct_weight * direct
            )

            selected_target = recommended_target(scores)

            selected = actual.loc[selected_target]

            regret = max(0.0, optimal_utility - selected["ActualUtility"])

            decision_records.append(
                {
                    **metadata,
                    "Configuration": name,
                    "RepairWeight": repair_weight,
                    "StaticWeight": static_weight,
                    "DirectWeight": direct_weight,
                    "SelectedTarget": selected_target,
                    "Regret": regret,
                    "StaticRegret": static_regret,
                    "RegretImprovement": static_regret - regret,
                    "SelectedYield": selected[YIELD],
                    "SelectedWater": selected[WATER],
                }
            )

    return (
        pd.DataFrame(context_records),
        pd.DataFrame(decision_records),
        pd.DataFrame(score_records),
    )


def main():

    start = time.perf_counter()

    summaries = []

    print("\nV5.3 CONTROLLER TRAINING DATA")

    print("Repair features:", len(REPAIR_FEATURES))

    print("Direct features:", len(PAIR_FEATURES))

    print("Configurations:", len(CONFIGURATIONS))

    for fold in FOLDS:
        fold_id = fold["FoldID"]

        if fold_id not in PILOT_FOLDS:
            continue

        fold_start = time.perf_counter()

        fold_dir = OUTPUT / fold_id
        fold_dir.mkdir(exist_ok=True)

        print(f"\nOUTER FOLD: {fold_id}")

        complete_path = fold_dir / "complete.json"

        if complete_path.exists():
            with open(complete_path) as file:
                summaries.append(json.load(file))

            print("Already completed. Skipping.")

            continue

        base_training = DATASET.loc[fold["BaseTrainingRows"]].copy()

        adaptation = DATASET.loc[fold["AdaptationTrainingRows"]].copy()

        outer_validation = DATASET.loc[fold["ValidationRows"]].copy()

        group_column = "Year" if fold["Scheme"] == "temporal" else "Region"

        assert set(adaptation[group_column]).isdisjoint(outer_validation[group_column])

        assert set(base_training[group_column]).isdisjoint(
            outer_validation[group_column]
        )

        splitter = GroupKFold(n_splits=5)

        context_frames = []
        decision_frames = []
        score_frames = []

        base_cache = {}

        for inner_fold, (train_idx, val_idx) in enumerate(
            splitter.split(adaptation, groups=adaptation[group_column]), start=1
        ):
            inner_start = time.perf_counter()

            print(f"\n  INNER FOLD {inner_fold}/5")

            inner_training = adaptation.iloc[train_idx].copy()

            inner_validation = adaptation.iloc[val_idx].copy()

            held_groups = set(inner_validation[group_column])

            inner_base = base_training[
                ~base_training[group_column].isin(held_groups)
            ].copy()

            assert set(inner_training[group_column]).isdisjoint(held_groups)

            assert set(inner_base[group_column]).isdisjoint(held_groups)

            assert len(inner_base) > 0

            cache_key = tuple(sorted(inner_base["RowID"]))

            if cache_key not in base_cache:
                base = SeasonalAgriShield(hyperparameters=BASE_PARAMETERS)

                base.train(inner_base)

                base_cache[cache_key] = base

            else:
                base = base_cache[cache_key]

            training_pairs = build_pairs(inner_training, base, training=True)

            validation_pairs = build_pairs(inner_validation, base, training=False)

            assert "ResidualDelta" not in (validation_pairs.columns)

            print("  Training pairs:", len(training_pairs))

            print("  Validation pairs:", len(validation_pairs))

            repair_models, direct_models = fit_models(training_pairs)

            scaler, reference = prepare_shift_reference(inner_training)

            contexts, decisions, scores = generate_controller_data(
                inner_validation,
                validation_pairs,
                repair_models,
                direct_models,
                scaler,
                reference,
                fold,
                inner_fold,
            )

            context_frames.append(contexts)
            decision_frames.append(decisions)
            score_frames.append(scores)

            print("  Controller contexts:", len(contexts))

            print("  Runtime:", round(time.perf_counter() - inner_start, 2))

        contexts = pd.concat(context_frames, ignore_index=True)

        decisions = pd.concat(decision_frames, ignore_index=True)

        scores = pd.concat(score_frames, ignore_index=True)

        expected_contexts = adaptation.groupby(GROUPS).ngroups

        assert len(contexts) == expected_contexts

        assert len(decisions) == (expected_contexts * len(CONFIGURATIONS))

        assert len(scores) == expected_contexts * 11

        assert not contexts.duplicated(GROUPS).any()

        assert not decisions.duplicated(GROUPS + ["Configuration"]).any()

        assert not scores.duplicated(GROUPS + ["IrrigationTarget"]).any()

        assert not contexts.isna().any().any()

        assert not decisions.isna().any().any()

        assert not scores.isna().any().any()

        metadata_columns = [
            "FoldID",
            "Scheme",
            "InnerFold",
            "Region",
            "Year",
            "Scenario",
            "Condition",
        ]

        controller_features = [
            column for column in contexts.columns if column not in metadata_columns
        ]

        assert np.isfinite(contexts[controller_features].to_numpy()).all()

        assert np.isfinite(decisions["Regret"].to_numpy()).all()

        contexts.to_csv(fold_dir / "inner_contexts.csv", index=False)

        decisions.to_csv(fold_dir / "inner_decisions.csv", index=False)

        scores.to_csv(fold_dir / "inner_scores.csv", index=False)

        with open(fold_dir / "controller_features.json", "w") as file:
            json.dump(controller_features, file, indent=2)

        # Save the full outer-training climate
        # reference for future outer inference.

        scaler, reference = prepare_shift_reference(adaptation)

        joblib.dump(
            {"scaler": scaler, "reference": reference, "features": CLIMATE_FEATURES},
            fold_dir / "climate_reference.joblib",
        )

        ranking = decisions.groupby(["Condition", "Configuration"], as_index=False).agg(
            Contexts=("Regret", "size"),
            MeanRegret=("Regret", "mean"),
            MaxRegret=("Regret", "max"),
        )

        ranking.to_csv(fold_dir / "inner_rankings.csv", index=False)

        shifted = decisions[decisions["Condition"] == "Climate Shift"]

        oracle = shifted.groupby(GROUPS)["Regret"].min().mean()

        fixed = shifted.groupby("Configuration")["Regret"].mean().sort_values()

        summary = {
            "FoldID": fold_id,
            "Scheme": fold["Scheme"],
            "InnerFolds": 5,
            "Contexts": len(contexts),
            "Configurations": len(CONFIGURATIONS),
            "DecisionEvaluations": len(decisions),
            "ControllerFeatures": len(controller_features),
            "BestFixedConfiguration": fixed.index[0],
            "BestFixedRegret": float(fixed.iloc[0]),
            "OracleRegret": float(oracle),
            "RuntimeSeconds": (time.perf_counter() - fold_start),
        }

        with open(complete_path, "w") as file:
            json.dump(summary, file, indent=2)

        summaries.append(summary)

        print("\n  INNER-FOLD RANKINGS")

        print(ranking.sort_values(["Condition", "MeanRegret"]).to_string(index=False))

        print("\n  Best fixed:", fixed.index[0])

        print("  Best fixed regret:", fixed.iloc[0])

        print("  Oracle regret:", oracle)

    summary = pd.DataFrame(summaries)

    summary.to_csv(OUTPUT / "training_summary.csv", index=False)

    print("\nCONTROLLER TRAINING SUMMARY")

    print(summary.to_string(index=False))

    print("\nTotal contexts:", summary["Contexts"].sum())

    print("Total decision evaluations:", summary["DecisionEvaluations"].sum())

    print("Total runtime:", time.perf_counter() - start)

    print("\nCONTROLLER TRAINING DATA COMPLETE")


if __name__ == "__main__":
    main()
