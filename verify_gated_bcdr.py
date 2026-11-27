import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from adaptive_selector import AdaptiveContextModel
from gated_bcdr import TARGET_COLUMNS, GatedBCDR

FROZEN = Path("frozen_agrishield")
OUTPUT = Path("results_v3")

base_model = joblib.load(FROZEN / "base_model.joblib")

repair_model = joblib.load(FROZEN / "repair_model.joblib")

selector = joblib.load(FROZEN / "selector.joblib")

rf_model = joblib.load(OUTPUT / "marginal_rf.joblib")

hgb_model = joblib.load(OUTPUT / "marginal_hgb.joblib")

with open(OUTPUT / "marginal_feature_names.json") as file:
    pair_features = json.load(file)

adaptive_model = AdaptiveContextModel(repair_model, selector)

model = GatedBCDR(
    base_model=base_model,
    adaptive_model=adaptive_model,
    rf_model=rf_model,
    hgb_model=hgb_model,
    pair_features=pair_features,
    threshold=0.002,
)

data = pd.read_csv("data/v3_development_features.csv")

data = data[data["Source"] == "Former V2 Holdout"].reset_index(drop=True)

assert len(data) == 2376

# Test 1: Predictions without actual outcomes.

blind_data = data.drop(columns=TARGET_COLUMNS, errors="ignore")

predictions = model.predict(blind_data)

log = pd.DataFrame(model.decision_log)

assert len(predictions) == len(data)

assert len(log) == 216

assert not predictions[TARGET_COLUMNS].isna().any().any()

print("TEST 1: Blind inference PASSED")

# Test 2: Outcome leakage protection.

modified_data = data.copy()

for column in TARGET_COLUMNS:
    modified_data[column] = 999999.0

modified_predictions = model.predict(modified_data)

assert np.allclose(
    predictions[TARGET_COLUMNS].to_numpy(),
    modified_predictions[TARGET_COLUMNS].to_numpy(),
)

print("TEST 2: Outcome leakage protection PASSED")

# Test 3: Accepted interventions must satisfy
# both confidence requirements.

accepted = log[log["Accepted"]]

assert (accepted["RF_Gain"] > model.threshold).all()

assert (accepted["HGB_Gain"] > model.threshold).all()

print("TEST 3: Ensemble confidence rule PASSED")

# Test 4: Rejected interventions preserve Static.

rejected = log[~log["Accepted"]]

assert (rejected["FinalTarget"] == rejected["StaticTarget"]).all()

assert (accepted["FinalTarget"] == accepted["AdaptiveTarget"]).all()

print("TEST 4: Decision preservation PASSED")

# Test 5: An extremely conservative gate
# must reproduce the Static model.

conservative_model = GatedBCDR(
    base_model=base_model,
    adaptive_model=adaptive_model,
    rf_model=rf_model,
    hgb_model=hgb_model,
    pair_features=pair_features,
    threshold=1e9,
)

conservative = conservative_model.predict(blind_data)

static = base_model.predict(blind_data)

assert np.allclose(
    conservative[TARGET_COLUMNS].to_numpy(), static[TARGET_COLUMNS].to_numpy()
)

print("TEST 5: Static fallback PASSED")

# Test 6: Verify that the returned predictions
# produce the targets recorded in the log.

check = predictions.copy()

check["PredictedUtility"] = (
    check["Dry yield (tonne/ha)"] / 15.0
    - 0.5 * check["Seasonal irrigation (mm)"] / 1000.0
)

groups = ["Region", "Year", "Scenario"]

selected_indices = check.groupby(groups)["PredictedUtility"].idxmax()

selected = check.loc[selected_indices, groups + ["IrrigationTarget"]]

verification = log.merge(selected, on=groups, validate="one_to_one")

assert (verification["FinalTarget"] == verification["IrrigationTarget"]).all()

print("TEST 6: Decision consistency PASSED")

# Save verification diagnostics.

log.to_csv(OUTPUT / "gated_architecture_verification.csv", index=False)

print("\nARCHITECTURE SUMMARY")

print("Decision contexts:", len(log))

print("Proposed changes:", (log["StaticTarget"] != log["AdaptiveTarget"]).sum())

print("Accepted changes:", log["Accepted"].sum())

print("\nDECISION REASONS\n")

print(log["Reason"].value_counts())

print("\nALL GATED BCDR TESTS PASSED")
