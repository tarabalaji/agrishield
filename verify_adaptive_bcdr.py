from itertools import combinations

import numpy as np
import pandas as pd

from adaptive_bcdr import AdaptiveBCDR
from bcdr import BCDR
from seasonal_models import MODULES, SeasonalAgriShield

data = pd.read_csv("data/expanded_development.csv")

training = data[data["Year"].between(2016, 2020)].copy()

validation = data[data["Year"] == 2021].copy()

base_model = SeasonalAgriShield()
base_model.load()

original = BCDR(base_model)
original.fit_repairs(training)

adaptive = AdaptiveBCDR(base_model)
adaptive.repairs = original.repairs

targets = [target for config in MODULES.values() for target in config["targets"]]

print("\nTEST 1: ZERO-STRENGTH EQUIVALENCE")

base_predictions = base_model.predict(validation)

adaptive_predictions = adaptive.predict(validation, repair_strengths={})

np.testing.assert_allclose(
    base_predictions[targets].to_numpy(),
    adaptive_predictions[targets].to_numpy(),
    rtol=1e-10,
    atol=1e-10,
)

print("PASSED: No repair reproduces the base model")

print("\nTEST 2: FULL-STRENGTH EQUIVALENCE")

for size in range(1, 3):
    for subset in combinations(MODULES, size):
        original_predictions = original.predict(
            validation, selected_modules=list(subset)
        )

        strengths = {module: 1.0 for module in subset}

        adaptive_predictions = adaptive.predict(validation, repair_strengths=strengths)

        np.testing.assert_allclose(
            original_predictions[targets].to_numpy(),
            adaptive_predictions[targets].to_numpy(),
            rtol=1e-10,
            atol=1e-10,
        )

        print("PASSED:", "|".join(subset))

print("\nTEST 3: PARTIAL REPAIR VALIDITY")

for module in MODULES:
    for strength in [0.25, 0.50, 0.75]:
        predictions = adaptive.predict(validation, repair_strengths={module: strength})

        assert np.isfinite(predictions[targets].to_numpy()).all()

        assert (predictions[targets] >= 0).all().all()

        assert predictions["MeanWaterStress"].between(0, 1).all()

        print(f"PASSED: {module} at {strength:.2f}")

print("\nTEST 4: DATASET INTEGRITY")

required_features = list(
    set(feature for config in MODULES.values() for feature in config["features"])
)

assert not data[required_features + targets].isna().any().any()

group_sizes = data.groupby(["Region", "Year", "Scenario"]).size()

assert (group_sizes == 11).all()

assert len(group_sizes) == 144

assert len(data) == 1584

print("PASSED: No missing model values")
print("PASSED: All irrigation strategies present")
print("PASSED: All 144 shifted contexts present")

print("\nALL VERIFICATION TESTS PASSED")
