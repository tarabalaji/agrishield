import json

import pandas as pd

from seasonal_models import SeasonalAgriShield

data = pd.read_csv("data/seasonal_features.csv")

train = data[data["Split"] == "train"].copy()

with open("results/fine_tuned_hyperparameters.json") as f:
    parameters = json.load(f)

model = SeasonalAgriShield(hyperparameters=parameters)

print("\nTRAINING BAYESIAN ARCHITECTURE\n")

model.train(train)

model.save()

print("\nBayesian models successfully saved.")
