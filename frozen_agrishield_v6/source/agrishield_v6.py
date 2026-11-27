import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from hybrid_controller_training import build_pairs, pairwise_scores

GROUPS = ["Region", "Year", "Scenario"]

TARGET_COLUMNS = [
    "MeanSoilWater",
    "TotalActualET",
    "MeanWaterStress",
    "Dry yield (tonne/ha)",
    "Seasonal irrigation (mm)",
]


class AgriShieldV6:
    def __init__(self, model_directory="frozen_agrishield_v6"):

        self.directory = Path(model_directory)

        with open(self.directory / "configuration.json") as file:
            self.config = json.load(file)

        self.base = joblib.load(self.directory / "base_model.joblib")

        self.repair = joblib.load(self.directory / "residual_repair.joblib")

        self.direct = joblib.load(self.directory / "direct_utility.joblib")

        self.repair_weight = self.config["RepairWeight"]

        self.direct_weight = self.config["DirectWeight"]

        self.targets = self.config["IrrigationTargets"]

        assert self.config["Version"] == "V6"

        assert self.repair_weight == 0.5

        assert self.direct_weight == 0.5

        assert np.isclose(self.repair_weight + self.direct_weight, 1.0)

    def prepare_inputs(self, data):

        # Remove all observed agricultural outcomes.

        inputs = data.drop(columns=TARGET_COLUMNS, errors="ignore").copy()

        inputs = inputs.sort_values(GROUPS + ["IrrigationTarget"]).reset_index(
            drop=True
        )

        assert not inputs.duplicated(GROUPS + ["IrrigationTarget"]).any()

        for _, group in inputs.groupby(GROUPS):
            targets = sorted(group["IrrigationTarget"].tolist())

            assert targets == self.targets, (
                "Every context must contain all 11 irrigation candidates."
            )

        return inputs

    def predict_pairs(self, data):

        inputs = self.prepare_inputs(data)

        pairs = build_pairs(inputs, self.base, training=False)

        repair_features = self.repair["features"]

        direct_features = self.direct["features"]

        assert not pairs[repair_features].isna().any().any()

        repair_rf = self.repair["models"]["RF"].predict(pairs[repair_features])

        repair_hgb = self.repair["models"]["HGB"].predict(pairs[repair_features])

        direct_rf = self.direct["models"]["RF"].predict(pairs[direct_features])

        direct_hgb = self.direct["models"]["HGB"].predict(pairs[direct_features])

        pairs["ResidualCorrection"] = (repair_rf + repair_hgb) / 2

        pairs["RepairedDeltaUtility"] = (
            pairs["BaseDeltaUtility"] + pairs["ResidualCorrection"]
        )

        pairs["DirectDeltaUtility"] = (direct_rf + direct_hgb) / 2

        pairs["HybridDeltaUtility"] = (
            self.repair_weight * pairs["RepairedDeltaUtility"]
            + self.direct_weight * pairs["DirectDeltaUtility"]
        )

        assert np.isfinite(pairs["HybridDeltaUtility"]).all()

        return pairs

    def predict(self, data):

        pairs = self.predict_pairs(data)

        recommendations = []

        candidate_scores = []

        for context, group in pairs.groupby(GROUPS):
            assert len(group) == 55

            static_scores = pairwise_scores(group, "BaseDeltaUtility")

            repair_scores = pairwise_scores(group, "RepairedDeltaUtility")

            direct_scores = pairwise_scores(group, "DirectDeltaUtility")

            hybrid_scores = pairwise_scores(group, "HybridDeltaUtility")

            assert np.allclose(hybrid_scores, 0.5 * repair_scores + 0.5 * direct_scores)

            static_index = int(np.argmax(static_scores))

            repair_index = int(np.argmax(repair_scores))

            direct_index = int(np.argmax(direct_scores))

            hybrid_index = int(np.argmax(hybrid_scores))

            sorted_scores = np.sort(hybrid_scores)

            decision_margin = sorted_scores[-1] - sorted_scores[-2]

            metadata = dict(zip(GROUPS, context))

            recommendations.append(
                {
                    **metadata,
                    "StaticTarget": self.targets[static_index],
                    "RepairTarget": self.targets[repair_index],
                    "DirectTarget": self.targets[direct_index],
                    "RecommendedTarget": self.targets[hybrid_index],
                    "DecisionChanged": (static_index != hybrid_index),
                    "DecisionMargin": float(decision_margin),
                    "RepairDirectAgreement": (repair_index == direct_index),
                    "RepairWeight": self.repair_weight,
                    "DirectWeight": self.direct_weight,
                }
            )

            for i, target in enumerate(self.targets):
                candidate_scores.append(
                    {
                        **metadata,
                        "IrrigationTarget": target,
                        "StaticScore": static_scores[i],
                        "RepairScore": repair_scores[i],
                        "DirectScore": direct_scores[i],
                        "HybridScore": hybrid_scores[i],
                        "Recommended": i == hybrid_index,
                    }
                )

        return (pd.DataFrame(recommendations), pd.DataFrame(candidate_scores))
