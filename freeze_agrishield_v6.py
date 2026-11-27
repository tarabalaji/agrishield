import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path("frozen_agrishield_v6")

SOURCE = ROOT / "source"
EVIDENCE = ROOT / "development_evidence"

SOURCE.mkdir(parents=True, exist_ok=True)
EVIDENCE.mkdir(parents=True, exist_ok=True)


LOCATIONS = {
    "merced": {
        "latitude": 37.3022,
        "longitude": -120.4830,
        "region": "california",
        "region_code": 0,
    },
    "visalia": {
        "latitude": 36.3302,
        "longitude": -119.2921,
        "region": "california",
        "region_code": 0,
    },
    "columbus": {
        "latitude": 41.4297,
        "longitude": -97.3684,
        "region": "nebraska",
        "region_code": 1,
    },
    "hastings": {
        "latitude": 40.5861,
        "longitude": -98.3899,
        "region": "nebraska",
        "region_code": 1,
    },
    "hereford": {
        "latitude": 34.8151,
        "longitude": -102.3977,
        "region": "texas",
        "region_code": 2,
    },
    "dumas": {
        "latitude": 35.8656,
        "longitude": -101.9732,
        "region": "texas",
        "region_code": 2,
    },
}


SCENARIOS = [
    "historical",
    "moderate_warming",
    "severe_warming",
    "drought",
    "compound",
    "extreme_heatwave",
    "prolonged_dry_spell",
    "rainfall_redistribution",
    "compound_extreme",
]


def sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)

    return digest.hexdigest()


def save_json(data, path):

    with open(path, "w") as file:
        json.dump(data, file, indent=2)


def main():

    print("\nAGRISHIELD V6 FORMAL FREEZE")

    manifest_path = ROOT / "manifest.json"

    assert not manifest_path.exists(), (
        "V6 has already been frozen. Do not overwrite the existing manifest."
    )

    required_models = [
        "base_model.joblib",
        "residual_repair.joblib",
        "direct_utility.joblib",
        "configuration.json",
        "training_metadata.json",
    ]

    for filename in required_models:
        assert (ROOT / filename).exists()

    with open(ROOT / "configuration.json") as file:
        config = json.load(file)

    with open(ROOT / "training_metadata.json") as file:
        training = json.load(file)

    assert config["Version"] == "V6"
    assert config["RepairWeight"] == 0.5
    assert config["DirectWeight"] == 0.5
    assert config["WaterWeight"] == 0.5

    assert training["IndependentValidationPerformed"] is False

    development_locations = set(training["DevelopmentLocations"])

    assert development_locations.isdisjoint(LOCATIONS.keys())

    dataset_path = Path("results_v3/nested/indexed_development_data.csv")

    assert sha256(dataset_path) == (training["DevelopmentDatasetSHA256"])

    print("Model configuration verification: PASSED")
    print("Development dataset verification: PASSED")
    print("Location separation verification: PASSED")

    # Use exact scenario identifiers from the existing
    # climate-shift implementation.

    from climate_shift import SCENARIOS as EXISTING_SCENARIOS

    scenarios = list(EXISTING_SCENARIOS)

    assert len(scenarios) == 9
    assert "historical" in scenarios

    print("Frozen scenarios:", scenarios)

    # Archive the current Python source files.

    source_files = sorted(Path(".").glob("*.py"))

    for path in source_files:
        shutil.copy2(path, SOURCE / path.name)

    print("\nArchived Python files:", len(source_files))

    # Archive development evidence.

    evidence_files = [
        "results_v5/statistical_analysis/architecture_rankings.csv",
        "results_v5/statistical_analysis/paired_bootstrap_comparisons.csv",
        "results_v5/statistical_analysis/robustness_summary.csv",
        "results_v5/statistical_analysis/agricultural_tradeoffs.csv",
        "results_v5/statistical_analysis/analysis_metadata.json",
        "results_v5/controller/outer_results/outer_summary.csv",
        "results_v5/controller/outer_results/outer_decisions.csv",
        "results_v6/verification/verification_metadata.json",
        "results/fine_tuned_hyperparameters.json",
        "results_v3/marginal_feature_names.json",
        "results_v3/temporal_feature_names.json",
        "results_v3/nested/outer_folds.json",
    ]

    for filename in evidence_files:
        path = Path(filename)

        assert path.exists(), f"Missing evidence file: {path}"

        shutil.copy2(path, EVIDENCE / path.name)

    print("Archived evidence files:", len(evidence_files))

    # Preserve the Python environment.

    requirements = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True
    )

    (ROOT / "requirements.txt").write_text(requirements)

    environment = {
        "PythonVersion": sys.version,
        "Platform": platform.platform(),
        "Machine": platform.machine(),
        "FreezeTimestampUTC": datetime.now(UTC).isoformat(),
    }

    save_json(environment, ROOT / "environment.json")

    # Define the independent evaluation protocol.

    protocol = {
        "Project": "AgriShield",
        "Version": "V6",
        "Architecture": "Fixed Repair50",
        "FreezeTimestampUTC": environment["FreezeTimestampUTC"],
        "ModelParameters": {
            "RepairWeight": 0.5,
            "DirectWeight": 0.5,
            "WaterWeight": 0.5,
            "YieldReference": 15.0,
            "WaterReference": 1000.0,
        },
        "IndependentLocations": LOCATIONS,
        "Years": [2022, 2023, 2024, 2025],
        "Scenarios": scenarios,
        "IrrigationTargets": list(range(0, 101, 10)),
        "ExpectedLocations": 6,
        "ExpectedLocationYearClusters": 24,
        "ExpectedContexts": 216,
        "ExpectedHistoricalContexts": 24,
        "ExpectedShiftedContexts": 192,
        "ExpectedSeasonalSimulations": 2376,
        "PrimaryMetric": "Mean decision regret",
        "PrimaryCondition": "Climate Shift",
        "PrimaryComparison": {"Candidate": "AgriShield V6", "Baseline": "Static"},
        "Baselines": [
            "Static",
            "Standard Full Retraining",
            "Temporal Full Retraining",
            "Direct Utility HGB",
            "Direct Utility Ensemble",
            "Direct Climate Only",
            "Marginal-Only Ensemble",
            "V5.2 Residual Repair",
            "Fixed Repair25",
            "Fixed Repair75",
        ],
        "SecondaryMetrics": [
            "Mean selected utility",
            "Mean crop yield",
            "Mean irrigation consumption",
            "Optimal decision rate",
            "Maximum regret",
            "95th percentile regret",
            "Historical regret",
            "Inference runtime",
            "Win loss tie counts",
        ],
        "StatisticalAnalysis": {
            "Method": "Paired cluster bootstrap",
            "PrimaryCluster": "LocationYear",
            "SensitivityCluster": "Location",
            "BootstrapIterations": 10000,
            "ConfidenceLevel": 0.95,
            "RandomSeed": 42,
            "Difference": ("Baseline regret minus V6 regret"),
            "PrimarySuccessCriterion": (
                "Lower confidence bound for mean "
                "regret improvement over static "
                "is greater than zero"
            ),
            "SecondaryComparisons": "Exploratory",
        },
        "EvaluationRules": [
            "No training on independent test outcomes",
            "No hyperparameter changes after freeze",
            "No blending weight changes after freeze",
            "No removal of unfavorable test contexts",
            "Report all completed evaluation results",
            "Separate historical and shifted results",
            "Verify weather separation before evaluation",
            "Use observed agricultural outcomes only for scoring predictions",
        ],
        "Limitations": [
            "Geographic holdout rather than independent temporal forecasting",
            "Full-season weather information assumed",
            "AquaCrop simulation rather than field trials",
            "Potential spatial weather correlation",
            "Limited number of geographic clusters",
            "Final architecture selected using development results",
        ],
    }

    save_json(protocol, ROOT / "independent_protocol.json")

    # Generate cryptographic fingerprints.

    artifacts = sorted(
        path
        for path in ROOT.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    )

    manifest = {
        "Version": "V6",
        "Architecture": "Fixed Repair50",
        "FreezeTimestampUTC": environment["FreezeTimestampUTC"],
        "ArtifactCount": len(artifacts),
        "Artifacts": {
            str(path.relative_to(ROOT)): {
                "SHA256": sha256(path),
                "Bytes": path.stat().st_size,
            }
            for path in artifacts
        },
    }

    save_json(manifest, manifest_path)

    # Verify every archived artifact.

    for filename, metadata in manifest["Artifacts"].items():
        path = ROOT / filename

        assert path.exists()

        assert sha256(path) == metadata["SHA256"]

    print("\nFREEZE SUMMARY")

    print("Architecture: Fixed Repair50")
    print("Repair weight: 0.5")
    print("Direct weight: 0.5")
    print("Development locations:", len(development_locations))
    print("Independent locations:", len(LOCATIONS))
    print("Expected independent contexts: 216")
    print("Expected independent simulations: 2376")
    print("Frozen artifacts:", len(artifacts))
    print("Manifest:", manifest_path)

    print("\nAll integrity checks: PASSED")

    print("\nAGRISHIELD V6 FORMALLY FROZEN")


if __name__ == "__main__":
    main()
