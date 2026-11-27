import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("independent_test_v6/results")
OUT = ROOT / "statistical_analysis"

V6 = "AgriShield V6"

KEYS = ["Region", "Year", "Scenario"]

N = 10000
SEED = 42


def sha(path):

    return hashlib.sha256(path.read_bytes()).hexdigest()


def bootstrap(frame, cluster, column):

    # Resample entire paired clusters,
    # retaining all scenarios within each cluster.

    grouped = frame.groupby(cluster)[column].agg(["sum", "count"])

    sums = grouped["sum"].to_numpy()

    counts = grouped["count"].to_numpy()

    rng = np.random.default_rng(SEED)

    draws = rng.integers(0, len(grouped), size=(N, len(grouped)))

    estimates = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)

    low, high = np.quantile(estimates, [0.025, 0.975])

    return float(low), float(high), len(grouped)


def main():

    OUT.mkdir(parents=True, exist_ok=True)

    print("\nAGRISHIELD V6 FINAL STATISTICAL ANALYSIS")

    meta = json.loads((ROOT / "evaluation_metadata.json").read_text())

    path = ROOT / "independent_decisions.csv"

    assert sha(path) == meta["DecisionsSHA256"]

    assert sha(Path("frozen_agrishield_v6/manifest.json")) == meta["V6ManifestSHA256"]

    assert (
        sha(Path("frozen_v6_baselines/manifest.json")) == meta["BaselineManifestSHA256"]
    )

    print("Evaluation integrity: PASSED")

    d = pd.read_csv(path)

    assert len(d) == 2376

    assert not d.duplicated(KEYS + ["Method"]).any()

    assert set(d.Method) == set(meta["Methods"])

    assert np.isfinite(d[["Regret", "SelectedYield", "SelectedWater"]]).all().all()

    assert (d.Regret >= 0).all()

    assert d.groupby("Method").size().eq(216).all()

    rows = []

    tradeoffs = []

    locations = []

    leaveouts = []

    for condition, expected in [("Climate Shift", 192), ("Historical", 24)]:
        print(f"\nANALYZING: {condition}")

        sub = d[d.Condition == condition]

        candidate = sub[sub.Method == V6]

        assert len(candidate) == expected

        for method in meta["Methods"]:
            if method == V6:
                continue

            baseline = sub[sub.Method == method]

            p = baseline.merge(
                candidate, on=KEYS, suffixes=("_base", "_v6"), validate="one_to_one"
            )

            assert len(p) == expected == len(baseline)

            p["LocationYear"] = p.Region + "_" + p.Year.astype(str)

            assert p.LocationYear.nunique() == 24

            assert p.Region.nunique() == 6

            assert p.groupby("LocationYear").size().eq(expected // 24).all()

            p["Gain"] = p.Regret_base - p.Regret_v6

            p["YieldChange"] = p.SelectedYield_v6 - p.SelectedYield_base

            p["WaterSaved"] = p.SelectedWater_base - p.SelectedWater_v6

            for cluster in ["LocationYear", "Region"]:
                lo, hi, k = bootstrap(p, cluster, "Gain")

                primary = (
                    condition == "Climate Shift"
                    and method == "Static"
                    and cluster == "LocationYear"
                )

                baseline_regret = p.Regret_base.mean()

                rows.append(
                    {
                        "Condition": condition,
                        "Baseline": method,
                        "Cluster": cluster,
                        "Clusters": k,
                        "Contexts": len(p),
                        "Primary": primary,
                        "BaselineMeanRegret": baseline_regret,
                        "V6MeanRegret": p.Regret_v6.mean(),
                        "MeanGain": p.Gain.mean(),
                        "ReductionPercent": (
                            100 * p.Gain.mean() / baseline_regret
                            if baseline_regret > 0
                            else np.nan
                        ),
                        "CI95Lower": lo,
                        "CI95Upper": hi,
                        "CIAboveZero": lo > 0,
                        "Improved": int((p.Gain > 1e-10).sum()),
                        "Worsened": int((p.Gain < -1e-10).sum()),
                        "Tied": int((p.Gain.abs() <= 1e-10).sum()),
                    }
                )

                yl, yh, _ = bootstrap(p, cluster, "YieldChange")

                wl, wh, _ = bootstrap(p, cluster, "WaterSaved")

                tradeoffs.append(
                    {
                        "Condition": condition,
                        "Baseline": method,
                        "Cluster": cluster,
                        "YieldChangeTonnesPerHa": (p.YieldChange.mean()),
                        "YieldCI95Lower": yl,
                        "YieldCI95Upper": yh,
                        "WaterSavedMM": p.WaterSaved.mean(),
                        "WaterCI95LowerMM": wl,
                        "WaterCI95UpperMM": wh,
                        "WaterSavedM3PerHa": (10 * p.WaterSaved.mean()),
                        "WaterCI95LowerM3PerHa": 10 * wl,
                        "WaterCI95UpperM3PerHa": 10 * wh,
                    }
                )

            # Location-specific robustness

            for region, group in p.groupby("Region"):
                locations.append(
                    {
                        "Condition": condition,
                        "Baseline": method,
                        "Region": region,
                        "Contexts": len(group),
                        "MeanGain": group.Gain.mean(),
                        "BaselineMeanRegret": (group.Regret_base.mean()),
                        "V6MeanRegret": (group.Regret_v6.mean()),
                    }
                )

                # Leave-one-location-out sensitivity

                remaining = p[p.Region != region]

                leaveouts.append(
                    {
                        "Condition": condition,
                        "Baseline": method,
                        "ExcludedRegion": region,
                        "Contexts": len(remaining),
                        "MeanGain": remaining.Gain.mean(),
                    }
                )

            print(f"Completed: {method}")

    results = pd.DataFrame(rows)

    assert len(results) == 40

    assert results.Primary.sum() == 1

    primary = results[results.Primary].iloc[0]

    assert np.isclose(primary.MeanGain, meta["PrimaryMeanRegretImprovement"])

    results.to_csv(OUT / "paired_bootstrap_comparisons.csv", index=False)

    pd.DataFrame(tradeoffs).to_csv(OUT / "agricultural_tradeoffs.csv", index=False)

    pd.DataFrame(locations).to_csv(OUT / "location_robustness.csv", index=False)

    pd.DataFrame(leaveouts).to_csv(OUT / "leave_one_location_out.csv", index=False)

    summary = {
        "Iterations": N,
        "Seed": SEED,
        "ConfidenceLevel": 0.95,
        "Interval": "Percentile paired cluster bootstrap",
        "PrimarySuccess": bool(primary.CIAboveZero),
        "PrimaryMeanGain": float(primary.MeanGain),
        "PrimaryCI95": [float(primary.CI95Lower), float(primary.CI95Upper)],
        "DecisionsSHA256": sha(path),
        "ExploratoryIntervalsUnadjusted": True,
        "ModelsRetrained": False,
    }

    (OUT / "analysis_metadata.json").write_text(json.dumps(summary, indent=2))

    cols = [
        "Baseline",
        "Cluster",
        "MeanGain",
        "CI95Lower",
        "CI95Upper",
        "ReductionPercent",
    ]

    for condition in ["Climate Shift", "Historical"]:
        print("\n" + condition.upper())

        print(
            results[results.Condition == condition][cols].to_string(
                index=False, float_format=lambda x: f"{x:.8f}"
            )
        )

    print("\nPRIMARY RESULT")

    print(json.dumps(summary, indent=2))

    print("\nPRIMARY SUCCESS CRITERION")

    if primary.CIAboveZero:
        print("MET: The primary confidence interval lies entirely above zero.")

    else:
        print(
            "NOT MET: The primary confidence interval does not lie entirely above zero."
        )

    print("\nSTATIC COMPARISON: LEAVE ONE LOCATION OUT")

    l = pd.DataFrame(leaveouts)

    print(
        l[(l.Condition == "Climate Shift") & (l.Baseline == "Static")].to_string(
            index=False
        )
    )

    print("\nSTATIC COMPARISON: LOCATION ROBUSTNESS")

    loc = pd.DataFrame(locations)

    print(
        loc[(loc.Condition == "Climate Shift") & (loc.Baseline == "Static")].to_string(
            index=False
        )
    )

    print("\nAGRICULTURAL TRADEOFFS")

    t = pd.DataFrame(tradeoffs)

    print(
        t[(t.Condition == "Climate Shift") & (t.Cluster == "LocationYear")].to_string(
            index=False
        )
    )

    print("\nSaved:", OUT)

    print("\nAGRISHIELD V6 STATISTICAL ANALYSIS COMPLETE")


if __name__ == "__main__":
    main()
