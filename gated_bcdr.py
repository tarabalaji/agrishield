import numpy as np
import pandas as pd

from seasonal_models import MODULES

GROUPS = ["Region", "Year", "Scenario"]

YIELD_COLUMN = "Dry yield (tonne/ha)"
WATER_COLUMN = "Seasonal irrigation (mm)"

TARGET_COLUMNS = [target for config in MODULES.values() for target in config["targets"]]


class GatedBCDR:
    def __init__(
        self,
        base_model,
        adaptive_model,
        rf_model,
        hgb_model,
        pair_features,
        threshold=0.002,
        water_weight=0.5,
    ):

        self.base_model = base_model
        self.adaptive_model = adaptive_model

        self.rf_model = rf_model
        self.hgb_model = hgb_model

        self.pair_features = pair_features

        self.threshold = threshold
        self.water_weight = water_weight

        self.decision_log = []

        if threshold < 0:
            raise ValueError("Threshold must be nonnegative.")

        if water_weight != 0.5:
            raise ValueError("Marginal models were trained with water_weight=0.5.")

    def calculate_utility(self, predictions):

        return (
            predictions[YIELD_COLUMN] / 15.0
            - self.water_weight * predictions[WATER_COLUMN] / 1000.0
        )

    def construct_pair(self, context, static_target, adaptive_target):

        target_a = min(static_target, adaptive_target)

        target_b = max(static_target, adaptive_target)

        features = context.to_dict()

        features.update(
            {
                "TargetA": target_a,
                "TargetB": target_b,
                "TargetDifference": target_b - target_a,
                "TargetMidpoint": (target_a + target_b) / 2,
            }
        )

        pair = pd.DataFrame([features])

        return pair[self.pair_features]

    def assess_intervention(self, context, static_target, adaptive_target):

        if static_target == adaptive_target:
            return {
                "Accepted": False,
                "RF_Gain": 0.0,
                "HGB_Gain": 0.0,
                "EnsembleGain": 0.0,
                "Reason": "Same decision",
            }

        pair = self.construct_pair(context, static_target, adaptive_target)

        direction = np.sign(adaptive_target - static_target)

        rf_gain = float(self.rf_model.predict(pair)[0] * direction)

        hgb_gain = float(self.hgb_model.predict(pair)[0] * direction)

        ensemble_gain = min(rf_gain, hgb_gain)

        accepted = ensemble_gain > self.threshold

        if accepted:
            reason = "Confident improvement"

        elif rf_gain <= 0 or hgb_gain <= 0:
            reason = "Insufficient model agreement"

        else:
            reason = "Below confidence threshold"

        return {
            "Accepted": bool(accepted),
            "RF_Gain": rf_gain,
            "HGB_Gain": hgb_gain,
            "EnsembleGain": ensemble_gain,
            "Reason": reason,
        }

    def predict(self, data):

        self.decision_log = []

        if not data.index.is_unique:
            raise ValueError("Input index must be unique.")

        # Remove simulator outcomes before inference.

        inputs = data.drop(columns=TARGET_COLUMNS, errors="ignore").copy()

        static_predictions = self.base_model.predict(inputs)

        adaptive_predictions = self.adaptive_model.predict(inputs)

        outputs = []

        for keys, group in inputs.groupby(GROUPS, sort=False):
            if len(group) != 11:
                raise ValueError("Each context must contain 11 irrigation strategies.")

            if set(group["IrrigationTarget"]) != set(range(0, 101, 10)):
                raise ValueError("Unexpected irrigation targets.")

            static = static_predictions.loc[group.index].copy()

            adaptive = adaptive_predictions.loc[group.index].copy()

            static_utility = self.calculate_utility(static)

            adaptive_utility = self.calculate_utility(adaptive)

            static_index = static_utility.idxmax()

            adaptive_index = adaptive_utility.idxmax()

            static_target = float(static.loc[static_index, "IrrigationTarget"])

            adaptive_target = float(adaptive.loc[adaptive_index, "IrrigationTarget"])

            assessment = self.assess_intervention(
                group.iloc[0], static_target, adaptive_target
            )

            if assessment["Accepted"]:
                selected = adaptive
                final_target = adaptive_target

            else:
                selected = static
                final_target = static_target

            outputs.append(selected)

            self.decision_log.append(
                {
                    **dict(zip(GROUPS, keys)),
                    "StaticTarget": static_target,
                    "AdaptiveTarget": adaptive_target,
                    "FinalTarget": final_target,
                    "Threshold": self.threshold,
                    **assessment,
                }
            )

        return pd.concat(outputs).loc[data.index]
