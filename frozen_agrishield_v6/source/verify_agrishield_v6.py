import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from agrishield_v6 import GROUPS, TARGET_COLUMNS, AgriShieldV6

OUTPUT = Path("results_v6/verification")

OUTPUT.mkdir(parents=True, exist_ok=True)


def main():

    start = time.perf_counter()

    print("\nAGRISHIELD V6 INFERENCE VERIFICATION")

    model = AgriShieldV6()

    data = pd.read_csv("results_v3/nested/indexed_development_data.csv")

    assert len(data) == 5874

    # Use development data only for verification.

    recommendations, scores = model.predict(data)

    assert len(recommendations) == 534

    assert len(scores) == 5874

    assert recommendations["RecommendedTarget"].isin(range(0, 101, 10)).all()

    print("\nCHECK 1: Output dimensions — PASSED")

    print("Contexts:", len(recommendations))

    print("Candidate scores:", len(scores))

    # Verify that no observed outcomes are needed.

    blind_data = data.drop(columns=TARGET_COLUMNS, errors="ignore")

    blind_recommendations, blind_scores = model.predict(blind_data)

    pd.testing.assert_frame_equal(recommendations, blind_recommendations)

    pd.testing.assert_frame_equal(scores, blind_scores)

    print("\nCHECK 2: Outcome-independent inference — PASSED")

    # Replace observed outcomes with arbitrary values.
    # Predictions must remain unchanged.

    corrupted_data = data.copy()

    rng = np.random.default_rng(42)

    for column in TARGET_COLUMNS:
        if column in corrupted_data.columns:
            corrupted_data[column] = rng.normal(100000, 10000, size=len(corrupted_data))

    corrupted_recommendations, corrupted_scores = model.predict(corrupted_data)

    pd.testing.assert_frame_equal(recommendations, corrupted_recommendations)

    pd.testing.assert_frame_equal(scores, corrupted_scores)

    print("\nCHECK 3: Outcome corruption resistance — PASSED")

    # Verify invariance to input row order.

    shuffled_data = data.sample(frac=1, random_state=42).reset_index(drop=True)

    shuffled_recommendations, shuffled_scores = model.predict(shuffled_data)

    pd.testing.assert_frame_equal(recommendations, shuffled_recommendations)

    pd.testing.assert_frame_equal(scores, shuffled_scores)

    print("\nCHECK 4: Input-order invariance — PASSED")

    # Verify the fixed 50/50 blending rule.

    expected_hybrid = 0.5 * scores["RepairScore"] + 0.5 * scores["DirectScore"]

    assert np.allclose(scores["HybridScore"], expected_hybrid)

    print("\nCHECK 5: Hybrid mathematical consistency — PASSED")

    # Verify exactly one recommendation per context.

    recommendation_counts = scores.groupby(GROUPS)["Recommended"].sum()

    assert (recommendation_counts == 1).all()

    selected = scores.loc[scores.groupby(GROUPS)["HybridScore"].idxmax()]

    selected = selected[GROUPS + ["IrrigationTarget"]].rename(
        columns={"IrrigationTarget": "ExpectedTarget"}
    )

    comparison = recommendations.merge(selected, on=GROUPS, validate="one_to_one")

    assert (comparison["RecommendedTarget"] == comparison["ExpectedTarget"]).all()

    print("\nCHECK 6: Decision selection consistency — PASSED")

    # Verify that incomplete candidate sets are rejected.

    rejected = False

    try:
        model.predict(data.iloc[1:].copy())

    except AssertionError:
        rejected = True

    assert rejected

    print("\nCHECK 7: Invalid candidate rejection — PASSED")

    # Benchmark single-context inference.

    first_context = data[GROUPS].iloc[0]

    mask = np.ones(len(data), dtype=bool)

    for column in GROUPS:
        mask &= (data[column] == first_context[column]).to_numpy()

    single_context = data[mask].copy()

    assert len(single_context) == 11

    # Warm-up.

    model.predict(single_context)

    runtimes = []

    for _ in range(20):
        trial_start = time.perf_counter()

        model.predict(single_context)

        runtimes.append(time.perf_counter() - trial_start)

    metadata = {
        "Version": "V6",
        "VerificationContexts": len(recommendations),
        "CandidateScores": len(scores),
        "ChecksPassed": 7,
        "DecisionChanges": int(recommendations["DecisionChanged"].sum()),
        "RepairDirectAgreementRate": float(
            recommendations["RepairDirectAgreement"].mean()
        ),
        "MeanDecisionMargin": float(recommendations["DecisionMargin"].mean()),
        "InferenceTrials": len(runtimes),
        "MeanInferenceMilliseconds": (float(np.mean(runtimes)) * 1000),
        "StdInferenceMilliseconds": (float(np.std(runtimes, ddof=1)) * 1000),
        "TotalVerificationRuntimeSeconds": (time.perf_counter() - start),
        "IndependentValidationPerformed": False,
    }

    recommendations.to_csv(OUTPUT / "development_recommendations.csv", index=False)

    scores.to_csv(OUTPUT / "development_candidate_scores.csv", index=False)

    with open(OUTPUT / "verification_metadata.json", "w") as file:
        json.dump(metadata, file, indent=2)

    print("\nVERIFICATION SUMMARY")

    print(json.dumps(metadata, indent=2))

    print("\nALL SEVEN VERIFICATION CHECKS PASSED")

    print("\nAGRISHIELD V6 INFERENCE VERIFIED")


if __name__ == "__main__":
    main()
