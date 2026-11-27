import ast
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Import definitions from the previous script
# without executing its main experiment.

source = Path("pairwise_repair_v5.py")

tree = ast.parse(source.read_text())

definitions = []

for node in tree.body:
    if isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id == "all_results"
        for target in node.targets
    ):
        break

    definitions.append(node)

module = ast.Module(body=definitions, type_ignores=[])

exec(compile(module, str(source), "exec"))  # noqa: S102

import json

with open("results_v3/temporal_feature_names.json") as file:
    TEMPORAL_FEATURES = json.load(file)

FULL_FEATURES = FEATURES.copy()  # noqa: F821

PHYSICAL_COLUMNS = [
    feature for feature in FULL_FEATURES if feature.startswith("Physical")
]

CONFIGURATIONS = {
    "Full V5.2": {"features": FULL_FEATURES, "objective": "Residual", "weighted": True},
    "No Physical Features": {
        "features": [
            feature for feature in FULL_FEATURES if feature not in PHYSICAL_COLUMNS
        ],
        "objective": "Residual",
        "weighted": True,
    },
    "No Temporal Features": {
        "features": [
            feature for feature in FULL_FEATURES if feature not in TEMPORAL_FEATURES
        ],
        "objective": "Residual",
        "weighted": True,
    },
    "Uniform Weighting": {
        "features": FULL_FEATURES,
        "objective": "Residual",
        "weighted": False,
    },
    "Direct Matched Features": {
        "features": FULL_FEATURES,
        "objective": "Direct",
        "weighted": True,
    },
    "Direct Climate Only": {
        "features": PAIR_FEATURES,  # noqa: F821
        "objective": "Direct",
        "weighted": True,
    },
}

ABLATION_STRENGTHS = [0.50, 0.75, 1.00]


def calculate_weights(training):

    adjacent = (training["TargetDifference"] == 10).astype(float)

    near_tie = np.exp(-training["ActualDeltaUtility"].abs() / 0.02)

    near_optimal = np.exp(-training[["ActualGapA", "ActualGapB"]].max(axis=1) / 0.03)

    return 1.0 + 2.0 * adjacent + 3.0 * near_tie + 4.0 * near_optimal


def create_models():

    return {
        "RF": RandomForestRegressor(  # noqa: F821
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=5,
            max_features=0.7,
            random_state=42,
            n_jobs=-1,
        ),
        "HGB": HistGradientBoostingRegressor(  # noqa: F821
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=42,
            early_stopping=False,
        ),
    }


def fit_configuration(training, config):

    features = config["features"]

    target = (
        "ResidualDelta" if config["objective"] == "Residual" else "ActualDeltaUtility"
    )

    weights = calculate_weights(training) if config["weighted"] else None

    models = create_models()

    for name, model in models.items():
        start = time.perf_counter()

        model.fit(training[features], training[target], sample_weight=weights)

        print(f"  {name} training: {time.perf_counter() - start:.2f}s")

    return models


def predict_correction(models, validation, config):

    features = config["features"]

    predictions = (
        models["RF"].predict(validation[features])
        + models["HGB"].predict(validation[features])
    ) / 2

    if config["objective"] == "Direct":
        # Convert direct predictions into an
        # equivalent correction so evaluation
        # uses the same ranking procedure.

        predictions = predictions - validation["BaseDeltaUtility"].to_numpy()

    assert np.isfinite(predictions).all()

    return predictions


all_results = []

runtime_records = []

start = time.perf_counter()

print("\nV5.2 FEATURE AND OBJECTIVE ABLATIONS")

for name, config in CONFIGURATIONS.items():
    print(
        name,
        "| Features:",
        len(config["features"]),
        "| Objective:",
        config["objective"],
        "| Weighted:",
        config["weighted"],
    )


for fold in folds:  # noqa: F821
    fold_id = fold["FoldID"]

    if fold_id not in PILOT_FOLDS:  # noqa: F821
        continue

    print(f"\nFOLD: {fold_id}")

    base = joblib.load(NESTED / "repair_cache" / fold_id / "base_model.joblib")  # noqa: F821

    adaptation = dataset.loc[fold["AdaptationTrainingRows"]].copy()  # noqa: F821

    validation = dataset.loc[fold["ValidationRows"]].copy()  # noqa: F821

    group_column = "Year" if fold["Scheme"] == "temporal" else "Region"

    assert set(adaptation[group_column]).isdisjoint(validation[group_column])

    training_pairs = build_pairs(adaptation, base, training=True)  # noqa: F821

    validation_pairs = build_pairs(validation, base, training=False)  # noqa: F821

    assert "ResidualDelta" not in (validation_pairs.columns)

    for name, config in CONFIGURATIONS.items():
        print(f"\n{name}")

        config_start = time.perf_counter()

        if name == "Full V5.2":
            # Reuse previously trained models.

            bundle = joblib.load(OUTPUT / f"{fold_id}_pairwise_repair.joblib")  # noqa: F821

            assert bundle["features"] == (config["features"])

            models = bundle["models"]

            cached = True

        else:
            models = fit_configuration(training_pairs, config)

            cached = False

        correction = predict_correction(models, validation_pairs, config)

        # Direct models are evaluated at full
        # strength to isolate their objective.

        strengths = [1.0] if config["objective"] == "Direct" else ABLATION_STRENGTHS

        for strength in strengths:
            result = evaluate_pairs(  # noqa: F821
                validation, validation_pairs, correction, "Ensemble", strength, fold
            )

            result["Configuration"] = name

            result["FeatureCount"] = len(config["features"])

            result["Objective"] = config["objective"]

            result["Weighted"] = config["weighted"]

            all_results.append(result)

            shifted = result[result["Condition"] == "Climate Shift"]

            print(
                f"  Strength {strength:.2f}"
                f" | Regret: "
                f"{shifted['Regret'].mean():.8f}"
                f" | Improved: "
                f"{(shifted['Gain'] > 1e-10).sum()}"
                f" | Worsened: "
                f"{(shifted['Gain'] < -1e-10).sum()}"
            )

        runtime_records.append(
            {
                "FoldID": fold_id,
                "Configuration": name,
                "Cached": cached,
                "RuntimeSeconds": (time.perf_counter() - config_start),
            }
        )

        if not cached:
            safe_name = name.lower().replace(" ", "_")

            joblib.dump(
                {
                    "models": models,
                    "features": config["features"],
                    "objective": config["objective"],
                    "weighted": config["weighted"],
                },
                OUTPUT / f"{fold_id}_{safe_name}.joblib",  # noqa: F821
            )


results = pd.concat(all_results, ignore_index=True)

assert not results.isna().any().any()

assert (results["Regret"] >= -1e-10).all()

# Verify that the cached reference architecture
# exactly reproduces the previous experiment.

reference = pd.read_csv(OUTPUT / "pairwise_pilot_decisions.csv")  # noqa: F821

reference = reference[
    (reference["Model"] == "Ensemble")
    & (reference["Strength"].isin(ABLATION_STRENGTHS))
]

reference = reference[["FoldID"] + GROUPS + ["Strength", "Regret"]].rename(  # noqa: F821
    columns={"Regret": "ReferenceRegret"}
)

full = results[results["Configuration"] == "Full V5.2"]

verification = full.merge(
    reference,
    on=["FoldID"] + GROUPS + ["Strength"],  # noqa: F821
    validate="one_to_one",
)

assert len(verification) == len(full)

assert np.allclose(
    verification["Regret"], verification["ReferenceRegret"], atol=1e-10, rtol=0
)

results["Improved"] = results["Gain"] > 1e-10

results["Worsened"] = results["Gain"] < -1e-10

summary = results.groupby(
    ["Scheme", "Condition", "Configuration", "Strength"], as_index=False
).agg(
    Contexts=("Regret", "size"),
    Features=("FeatureCount", "first"),
    MeanRegret=("Regret", "mean"),
    MaxRegret=("Regret", "max"),
    StaticRegret=("StaticRegret", "mean"),
    MeanYield=("SelectedYield", "mean"),
    MeanWater=("SelectedWater", "mean"),
    Improved=("Improved", "sum"),
    Worsened=("Worsened", "sum"),
)

summary["ReductionVsStaticPercent"] = (
    100
    * (summary["StaticRegret"] - summary["MeanRegret"])
    / summary["StaticRegret"].clip(lower=1e-12)
)

# Matched full-strength comparisons.

full_strength = summary[summary["Strength"] == 1.0].copy()

full_reference = full_strength[full_strength["Configuration"] == "Full V5.2"][
    ["Scheme", "Condition", "MeanRegret"]
].rename(columns={"MeanRegret": "FullV52Regret"})

full_strength = full_strength.merge(
    full_reference, on=["Scheme", "Condition"], validate="many_to_one"
)

full_strength["RegretChangePercent"] = (
    100
    * (full_strength["MeanRegret"] - full_strength["FullV52Regret"])
    / full_strength["FullV52Regret"].clip(lower=1e-12)
)

# Paired comparisons against full V5.2.

paired = (
    results[results["Strength"] == 1.0]
    .pivot(
        index=["FoldID", "Scheme", "Condition"] + GROUPS,  # noqa: F821
        columns="Configuration",
        values="Regret",
    )
    .reset_index()
)

paired_records = []

for name in CONFIGURATIONS:
    if name == "Full V5.2":
        continue

    for keys, group in paired.groupby(["Scheme", "Condition"]):
        difference = group[name] - group["Full V5.2"]

        paired_records.append(
            {
                "Scheme": keys[0],
                "Condition": keys[1],
                "Configuration": name,
                "FullBetter": (difference > 1e-10).sum(),
                "AblationBetter": (difference < -1e-10).sum(),
                "Tied": (difference.abs() <= 1e-10).sum(),
                "MeanRegretIncrease": (difference.mean()),
            }
        )

paired_summary = pd.DataFrame(paired_records)

results.to_csv(OUTPUT / "ablation_decisions.csv", index=False)  # noqa: F821

summary.to_csv(OUTPUT / "ablation_summary.csv", index=False)  # noqa: F821

full_strength.to_csv(OUTPUT / "ablation_full_strength.csv", index=False)  # noqa: F821

paired_summary.to_csv(OUTPUT / "ablation_paired_summary.csv", index=False)  # noqa: F821

pd.DataFrame(runtime_records).to_csv(OUTPUT / "ablation_runtime.csv", index=False)  # noqa: F821

print("\nV5.2 ABLATION RESULTS")

for scheme in ["temporal", "geographic"]:
    for condition in ["Climate Shift", "Historical"]:
        print(f"\n{scheme.upper()} — {condition}")

        subset = full_strength[
            (full_strength["Scheme"] == scheme)
            & (full_strength["Condition"] == condition)
        ]

        print(
            subset[
                [
                    "Configuration",
                    "Features",
                    "MeanRegret",
                    "MaxRegret",
                    "RegretChangePercent",
                    "Improved",
                    "Worsened",
                ]
            ]
            .sort_values("MeanRegret")
            .to_string(index=False)
        )

        print("\nPAIRED COMPARISONS")

        print(
            paired_summary[
                (paired_summary["Scheme"] == scheme)
                & (paired_summary["Condition"] == condition)
            ][
                [
                    "Configuration",
                    "FullBetter",
                    "AblationBetter",
                    "Tied",
                    "MeanRegretIncrease",
                ]
            ].to_string(index=False)
        )

print("\nREFERENCE REPRODUCTION: PASSED")

print("Total decisions:", len(results))

print("Total runtime:", time.perf_counter() - start)

print("\nV5.2 ABLATIONS COMPLETE")
