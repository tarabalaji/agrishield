import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

CONTEXT_FEATURES = [
    "MeanMinTemp",
    "MeanMaxTemp",
    "TotalPrecipitation",
    "TotalReferenceET",
    "HotDays",
    "DryDays",
    "MaxTemperature",
    "TemperatureVariability",
    "RegionCode",
]

GROUP_COLUMNS = ["Region", "Year", "Scenario"]


class ContextBCDR:
    def __init__(
        self,
        bandwidth=2.0,
        shrinkage=0.5,
        beta=0.5,
        complexity_penalty=0.00005,
        budget=2,
    ):

        self.bandwidth = bandwidth
        self.shrinkage = shrinkage
        self.beta = beta
        self.complexity_penalty = complexity_penalty
        self.budget = budget

        self.scaler = StandardScaler()

    def fit(self, data):

        self.contexts = (
            data[GROUP_COLUMNS + CONTEXT_FEATURES]
            .drop_duplicates(GROUP_COLUMNS)
            .reset_index(drop=True)
        )

        self.context_matrix = self.scaler.fit_transform(self.contexts[CONTEXT_FEATURES])

        improvements = data.pivot(
            index=GROUP_COLUMNS, columns="Configuration", values="RegretImprovement"
        )

        context_index = pd.MultiIndex.from_frame(self.contexts[GROUP_COLUMNS])

        self.improvements = improvements.reindex(context_index)

        self.configurations = [
            name
            for name in self.improvements.columns
            if name == "None" or len(name.split("|")) <= self.budget
        ]

        return self

    def select(self, context):

        context = pd.DataFrame([context], columns=CONTEXT_FEATURES)

        transformed = self.scaler.transform(context)[0]

        distances = np.linalg.norm(self.context_matrix - transformed, axis=1)

        log_weights = -(distances**2) / (2 * self.bandwidth**2)

        log_weights -= log_weights.max()

        weights = np.exp(log_weights)
        weights /= weights.sum()

        weights = (1 - self.shrinkage) * weights + self.shrinkage / len(weights)

        records = []

        for configuration in self.configurations:
            if configuration == "None":
                records.append(
                    {
                        "Configuration": "None",
                        "ExpectedImprovement": 0.0,
                        "Uncertainty": 0.0,
                        "RepairCount": 0,
                        "Score": 0.0,
                    }
                )

                continue

            values = self.improvements[configuration].to_numpy()

            expected_improvement = np.sum(weights * values)

            # Estimate uncertainty using underlying
            # region-year clusters rather than
            # treating climate perturbations as
            # independent observations.

            uncertainty_data = self.contexts[["Region", "Year"]].copy()

            uncertainty_data["Weight"] = weights

            uncertainty_data["WeightedDeviation"] = weights * (
                values - expected_improvement
            )

            clusters = uncertainty_data.groupby(["Region", "Year"]).agg(
                Weight=("Weight", "sum"), Deviation=("WeightedDeviation", "sum")
            )

            n_clusters = len(clusters)

            uncertainty = np.sqrt(
                n_clusters / max(n_clusters - 1, 1) * np.sum(clusters["Deviation"] ** 2)
            )

            repair_count = len(configuration.split("|"))

            score = (
                expected_improvement
                - self.beta * uncertainty
                - self.complexity_penalty * repair_count
            )

            records.append(
                {
                    "Configuration": configuration,
                    "ExpectedImprovement": expected_improvement,
                    "Uncertainty": uncertainty,
                    "RepairCount": repair_count,
                    "Score": score,
                }
            )

        rankings = (
            pd.DataFrame(records)
            .sort_values(["Score", "RepairCount"], ascending=[False, True])
            .reset_index(drop=True)
        )

        best = rankings.iloc[0]["Configuration"]

        selected = [] if best == "None" else best.split("|")

        return selected, rankings


class ContextRepairModel:
    def __init__(self, bcdr, selector):

        self.bcdr = bcdr
        self.selector = selector
        self.selection_log = []

    def predict(self, data):

        data = data.reset_index(drop=True).copy()

        if "Scenario" not in data.columns:
            data["Scenario"] = "historical"

        outputs = []
        self.selection_log = []

        for keys, group in data.groupby(GROUP_COLUMNS):
            context = group.iloc[0][CONTEXT_FEATURES].to_dict()

            selected, rankings = self.selector.select(context)

            predictions = self.bcdr.predict(group, selected_modules=selected)

            outputs.append(predictions)

            self.selection_log.append(
                {
                    "Region": keys[0],
                    "Year": keys[1],
                    "Scenario": keys[2],
                    "SelectedModules": ("|".join(selected) or "None"),
                    "RepairCount": len(selected),
                    "ExpectedImprovement": rankings.iloc[0]["ExpectedImprovement"],
                    "Uncertainty": rankings.iloc[0]["Uncertainty"],
                    "Score": rankings.iloc[0]["Score"],
                }
            )

        return pd.concat(outputs).sort_index()
