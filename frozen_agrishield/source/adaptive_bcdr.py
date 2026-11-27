from itertools import combinations, product

from bcdr import BCDR
from seasonal_models import MODULES

REPAIR_STRENGTHS = [0.25, 0.50, 0.75, 1.00]


class AdaptiveBCDR(BCDR):
    def predict(self, data, repair_strengths=None):

        if repair_strengths is None:
            repair_strengths = {}

        for module, strength in repair_strengths.items():
            if module not in MODULES:
                raise ValueError(f"Unknown module: {module}")

            if not 0 <= strength <= 1:
                raise ValueError("Repair strength must be between 0 and 1")

        working = data.copy()

        for name, config in MODULES.items():
            X = working[config["features"]]

            strength = repair_strengths.get(name, 0.0)

            for target in config["targets"]:
                prediction = self.base_model.models[name][target].predict(X)

                prediction = self.base_model.constrain_predictions(target, prediction)

                if strength > 0:
                    correction = self.repairs[name][target].predict(X)

                    prediction = prediction + strength * correction

                working[target] = self.base_model.constrain_predictions(
                    target, prediction
                )

        return working


class AdaptiveRepairConfiguration:
    def __init__(self, model, repair_strengths):

        self.model = model
        self.repair_strengths = repair_strengths

    def predict(self, data):

        return self.model.predict(data, repair_strengths=self.repair_strengths)


def generate_configurations(budget=2, strengths=REPAIR_STRENGTHS):

    configurations = [{}]

    for size in range(1, budget + 1):
        for modules in combinations(MODULES, size):
            for values in product(strengths, repeat=size):
                configuration = dict(zip(modules, values))

                configurations.append(configuration)

    return configurations


def configuration_name(configuration):

    if not configuration:
        return "None"

    return "|".join(
        f"{module}:{configuration[module]:.2f}"
        for module in MODULES
        if module in configuration
    )


def configuration_cost(configuration):

    return sum(strength > 0 for strength in configuration.values())


def total_repair_strength(configuration):

    return sum(configuration.values())


if __name__ == "__main__":
    configurations = generate_configurations()

    names = [configuration_name(config) for config in configurations]

    assert len(configurations) == 113

    assert len(set(names)) == 113

    assert all(configuration_cost(config) <= 2 for config in configurations)

    print("ADAPTIVE BCDR CONFIGURATION TEST")

    print("\nTotal configurations:", len(configurations))

    for budget in range(3):
        count = sum(configuration_cost(config) == budget for config in configurations)

        print(f"{budget} active modules: {count}")

    print("\nExample configurations:")

    for config in configurations[:10]:
        print(configuration_name(config))

    print("\nCONFIGURATION TEST PASSED")
