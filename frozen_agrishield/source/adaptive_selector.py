import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from context_bcdr import CONTEXT_FEATURES, GROUP_COLUMNS

NUMERIC_FEATURES = [feature for feature in CONTEXT_FEATURES if feature != "RegionCode"]


class AdaptiveSelector:
    def __init__(
        self,
        bandwidth=2.0,
        shrinkage=0.5,
        utility_weight=0.1,
        beta=0.5,
        complexity_penalty=0.01,
        region_penalty=1.0,
        historical_protection=True,
        budget=2,
    ):

        self.bandwidth = bandwidth
        self.shrinkage = shrinkage
        self.utility_weight = utility_weight
        self.beta = beta
        self.complexity_penalty = complexity_penalty
        self.region_penalty = region_penalty
        self.historical_protection = historical_protection
        self.budget = budget

        self.scaler = StandardScaler()

    def fit(self, data):

        self.contexts = (
            data[GROUP_COLUMNS + CONTEXT_FEATURES]
            .drop_duplicates(GROUP_COLUMNS)
            .reset_index(drop=True)
        )

        self.context_matrix = self.scaler.fit_transform(self.contexts[NUMERIC_FEATURES])

        self.regions = self.contexts["RegionCode"].to_numpy()

        context_index = pd.MultiIndex.from_frame(self.contexts[GROUP_COLUMNS])

        regret = data.pivot(
            index=GROUP_COLUMNS, columns="Configuration", values="RegretImprovement"
        )

        utility = data.pivot(
            index=GROUP_COLUMNS,
            columns="Configuration",
            values="UtilityErrorImprovement",
        )

        self.configurations = [
            name
            for name in regret.columns
            if name == "None" or len(name.split("|")) <= self.budget
        ]

        self.regret_matrix = regret.reindex(
            index=context_index, columns=self.configurations
        ).to_numpy()

        self.utility_matrix = utility.reindex(
            index=context_index, columns=self.configurations
        ).to_numpy()

        assert np.isfinite(self.regret_matrix).all()
        assert np.isfinite(self.utility_matrix).all()

        # Normalize both signals using training data only.

        baseline = data[data["Configuration"] == "None"]

        self.regret_scale = max(baseline["BaselineRegret"].mean(), 1e-8)

        self.utility_scale = max(baseline["BaselineUtilityError"].mean(), 1e-8)

        self.normalized_regret = self.regret_matrix / self.regret_scale

        self.normalized_utility = self.utility_matrix / self.utility_scale

        self.combined_matrix = (
            self.normalized_regret + self.utility_weight * self.normalized_utility
        )

        clusters = self.contexts.groupby(["Region", "Year"]).ngroup().to_numpy()

        self.cluster_matrix = np.eye(clusters.max() + 1)[clusters].T

        self.repair_counts = np.array(
            [
                0 if name == "None" else len(name.split("|"))
                for name in self.configurations
            ]
        )

        self.total_strengths = np.array(
            [
                0.0
                if name == "None"
                else sum(float(part.split(":")[1]) for part in name.split("|"))
                for name in self.configurations
            ]
        )

        return self

    def calculate_weights(self, context):

        numeric_context = pd.DataFrame(
            [{feature: context[feature] for feature in NUMERIC_FEATURES}]
        )

        transformed = self.scaler.transform(numeric_context)[0]

        squared_distances = np.sum((self.context_matrix - transformed) ** 2, axis=1)

        squared_distances += self.region_penalty * (
            self.regions != context["RegionCode"]
        )

        log_weights = -squared_distances / (2 * self.bandwidth**2)

        log_weights -= log_weights.max()

        weights = np.exp(log_weights)

        weights /= weights.sum()

        weights = (1 - self.shrinkage) * weights + self.shrinkage / len(weights)

        return weights

    def select(self, context):

        weights = self.calculate_weights(context)

        expected_regret = weights @ self.regret_matrix

        expected_utility = weights @ self.utility_matrix

        expected_combined = weights @ self.combined_matrix

        deviations = self.combined_matrix - expected_combined

        weighted_deviations = weights[:, None] * deviations

        cluster_deviations = self.cluster_matrix @ weighted_deviations

        n_clusters = len(self.cluster_matrix)

        uncertainty = np.sqrt(
            n_clusters / max(n_clusters - 1, 1) * np.sum(cluster_deviations**2, axis=0)
        )

        scores = (
            expected_combined
            - self.beta * uncertainty
            - self.complexity_penalty * self.repair_counts
        )

        rankings = pd.DataFrame(
            {
                "Configuration": self.configurations,
                "ExpectedRegretImprovement": (expected_regret),
                "ExpectedUtilityImprovement": (expected_utility),
                "Uncertainty": uncertainty,
                "RepairCount": self.repair_counts,
                "TotalRepairStrength": (self.total_strengths),
                "Score": scores,
            }
        )

        # Do not activate repairs predicted to
        # increase decision regret.

        eligible = rankings[
            (rankings["ExpectedRegretImprovement"] > 0)
            | (rankings["Configuration"] == "None")
        ].copy()

        # Preserve the base model for explicitly
        # unmodified historical scenarios.

        if self.historical_protection and context.get("Scenario") == "historical":
            eligible = eligible[eligible["Configuration"] == "None"]

        eligible = eligible.sort_values(
            ["Score", "RepairCount", "TotalRepairStrength"],
            ascending=[False, True, True],
        ).reset_index(drop=True)

        best = eligible.iloc[0]["Configuration"]

        if best == "None":
            selected = {}

        else:
            selected = {
                part.split(":")[0]: float(part.split(":")[1])
                for part in best.split("|")
            }

        return selected, eligible


class AdaptiveContextModel:
    def __init__(self, repair_model, selector):

        self.repair_model = repair_model
        self.selector = selector
        self.selection_log = []

    def predict(self, data):

        data = data.reset_index(drop=True).copy()

        if "Scenario" not in data.columns:
            data["Scenario"] = "unknown"

        outputs = []
        self.selection_log = []

        for keys, group in data.groupby(GROUP_COLUMNS):
            context = group.iloc[0][CONTEXT_FEATURES].to_dict()

            context["Scenario"] = keys[2]

            selected, rankings = self.selector.select(context)

            predictions = self.repair_model.predict(group, repair_strengths=selected)

            outputs.append(predictions)

            best = rankings.iloc[0]

            self.selection_log.append(
                {
                    "Region": keys[0],
                    "Year": keys[1],
                    "Scenario": keys[2],
                    "Configuration": best["Configuration"],
                    "RepairCount": best["RepairCount"],
                    "TotalRepairStrength": best["TotalRepairStrength"],
                    "ExpectedRegretImprovement": best["ExpectedRegretImprovement"],
                    "ExpectedUtilityImprovement": best["ExpectedUtilityImprovement"],
                    "Uncertainty": best["Uncertainty"],
                    "Score": best["Score"],
                }
            )

        return pd.concat(outputs).sort_index()


if __name__ == "__main__":
    data = pd.read_csv("results_v2/adaptive_training.csv", keep_default_na=False)

    selector = AdaptiveSelector()
    selector.fit(data)

    contexts = data[GROUP_COLUMNS + CONTEXT_FEATURES].drop_duplicates(GROUP_COLUMNS)

    records = []

    for _, row in contexts.iterrows():
        selected, rankings = selector.select(row.to_dict())

        best = rankings.iloc[0].to_dict()

        best.update(
            {"Region": row["Region"], "Year": row["Year"], "Scenario": row["Scenario"]}
        )

        records.append(best)

    results = pd.DataFrame(records)

    print("\nADAPTIVE SELECTOR TEST")

    print("\nConfiguration frequencies:")

    print(results["Configuration"].value_counts().to_string())

    print("\nMean repair count:", results["RepairCount"].mean())

    print("Mean total repair strength:", results["TotalRepairStrength"].mean())

    print("Abstention rate:", (results["Configuration"] == "None").mean() * 100, "%")

    historical = results[results["Scenario"] == "historical"]

    assert (historical["Configuration"] == "None").all()

    assert (results["RepairCount"] <= 2).all()

    assert len(results) == 162

    results.to_csv("results_v2/adaptive_selector_test.csv", index=False)

    print("\nHistorical protection: PASSED")
    print("Repair budget constraint: PASSED")
    print("Context coverage: PASSED")

    print("\nADAPTIVE SELECTOR TEST COMPLETE")
