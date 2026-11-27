from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT = Path("results_v3")

predictions = pd.read_csv(OUTPUT / "marginal_oof_predictions.csv")

predictions = predictions[
    predictions["Model"].isin(
        ["Random Forest", "HistGradientBoosting", "Gradient Boosting"]
    )
].copy()

TOLERANCE = 1e-10

predictions["AbsolutePrediction"] = predictions["PredictedDeltaUtility"].abs()

predictions["CorrectDirection"] = np.sign(predictions["DeltaUtility"]) == np.sign(
    predictions["PredictedDeltaUtility"]
)

predictions["PairRegret"] = np.where(
    predictions["CorrectDirection"], 0, predictions["DeltaUtility"].abs()
)

predictions["Adjacent"] = predictions["TargetB"] - predictions["TargetA"] == 10

predictions["Critical"] = (predictions["TargetA"] == 30) & (
    predictions["TargetB"] == 40
)

THRESHOLDS = [0, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03]

results = []

for model_name, model_data in predictions.groupby("Model"):
    subsets = {
        "All Pairs": model_data,
        "Adjacent Pairs": model_data[model_data["Adjacent"]],
        "Critical 30-40": model_data[model_data["Critical"]],
    }

    for subset_name, subset in subsets.items():
        subset = subset[subset["DeltaUtility"].abs() > TOLERANCE]

        for threshold in THRESHOLDS:
            accepted = subset[subset["AbsolutePrediction"] >= threshold]

            if accepted.empty:
                continue

            results.append(
                {
                    "Model": model_name,
                    "Subset": subset_name,
                    "Threshold": threshold,
                    "TotalPairs": len(subset),
                    "AcceptedPairs": len(accepted),
                    "Coverage": (len(accepted) / len(subset)),
                    "DirectionAccuracy": (accepted["CorrectDirection"].mean()),
                    "MeanAcceptedRegret": (accepted["PairRegret"].mean()),
                    "MeanAbsoluteError": (
                        (accepted["DeltaUtility"] - accepted["PredictedDeltaUtility"])
                        .abs()
                        .mean()
                    ),
                }
            )

summary = pd.DataFrame(results)

summary.to_csv(OUTPUT / "marginal_confidence_calibration.csv", index=False)

columns = [
    "Model",
    "Threshold",
    "AcceptedPairs",
    "Coverage",
    "DirectionAccuracy",
    "MeanAcceptedRegret",
]

print("\nCRITICAL TRANSITION CONFIDENCE\n")

print(summary[summary["Subset"] == "Critical 30-40"][columns].to_string(index=False))

print("\nADJACENT TRANSITION CONFIDENCE\n")

print(summary[summary["Subset"] == "Adjacent Pairs"][columns].to_string(index=False))

# Evaluate agreement between the two strongest
# candidate marginal utility models.

keys = ["Region", "Year", "Scenario", "TargetA", "TargetB"]

rf = predictions[predictions["Model"] == "Random Forest"]

hgb = predictions[predictions["Model"] == "HistGradientBoosting"]

ensemble = rf.merge(hgb, on=keys, suffixes=("_RF", "_HGB"), validate="one_to_one")

assert np.allclose(ensemble["DeltaUtility_RF"], ensemble["DeltaUtility_HGB"])

ensemble["DeltaUtility"] = ensemble["DeltaUtility_RF"]

ensemble["EnsemblePrediction"] = (
    ensemble["PredictedDeltaUtility_RF"] + ensemble["PredictedDeltaUtility_HGB"]
) / 2

ensemble["Agreement"] = np.sign(ensemble["PredictedDeltaUtility_RF"]) == np.sign(
    ensemble["PredictedDeltaUtility_HGB"]
)

ensemble["MinimumMagnitude"] = np.minimum(
    ensemble["PredictedDeltaUtility_RF"].abs(),
    ensemble["PredictedDeltaUtility_HGB"].abs(),
)

ensemble["CorrectDirection"] = np.sign(ensemble["DeltaUtility"]) == np.sign(
    ensemble["EnsemblePrediction"]
)

ensemble["PairRegret"] = np.where(
    ensemble["CorrectDirection"], 0, ensemble["DeltaUtility"].abs()
)

ensemble_results = []

subsets = {
    "All Pairs": ensemble,
    "Adjacent Pairs": ensemble[ensemble["TargetB"] - ensemble["TargetA"] == 10],
    "Critical 30-40": ensemble[
        (ensemble["TargetA"] == 30) & (ensemble["TargetB"] == 40)
    ],
}

for subset_name, subset in subsets.items():
    subset = subset[subset["DeltaUtility"].abs() > TOLERANCE]

    for threshold in THRESHOLDS:
        accepted = subset[
            subset["Agreement"] & (subset["MinimumMagnitude"] >= threshold)
        ]

        if accepted.empty:
            continue

        ensemble_results.append(
            {
                "Subset": subset_name,
                "Threshold": threshold,
                "AcceptedPairs": len(accepted),
                "Coverage": (len(accepted) / len(subset)),
                "DirectionAccuracy": (accepted["CorrectDirection"].mean()),
                "MeanAcceptedRegret": (accepted["PairRegret"].mean()),
            }
        )

ensemble_summary = pd.DataFrame(ensemble_results)

ensemble_summary.to_csv(OUTPUT / "marginal_ensemble_calibration.csv", index=False)

print("\nENSEMBLE CONFIDENCE: CRITICAL 30-40\n")

print(
    ensemble_summary[ensemble_summary["Subset"] == "Critical 30-40"].to_string(
        index=False
    )
)

print("\nENSEMBLE CONFIDENCE: ADJACENT PAIRS\n")

print(
    ensemble_summary[ensemble_summary["Subset"] == "Adjacent Pairs"].to_string(
        index=False
    )
)

print("\nCONFIDENCE CALIBRATION COMPLETE")
