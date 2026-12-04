"""Check report outputs against the original six-method analysis."""
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def compare(actual, expected, keys):
    actual = pd.read_csv(actual).sort_values(keys).reset_index(drop=True)
    expected = pd.read_csv(expected).sort_values(keys).reset_index(drop=True)
    assert_frame_equal(actual[expected.columns], expected, check_dtype=False, atol=1e-10, rtol=1e-10)


if __name__ == "__main__":
    metrics = pd.read_csv(RESULTS / "satellite_metrics.csv")
    valid = metrics[metrics.all_phases_coverage_65pct.eq(1) & metrics.azimuth_deg.notna() & metrics.elevation_deg.notna()]
    assert len(metrics) == 268
    assert len(valid) == 235
    compare(RESULTS / "direction/candidate_scores.csv", ROOT / "tests/reference_scores.csv", ["trial", "candidate"])
    compare(RESULTS / "direction/predictions.csv", ROOT / "tests/reference_predictions.csv", ["trial", "method"])
    accuracy = pd.read_csv(RESULTS / "direction/accuracy.csv")
    assert accuracy.correct.tolist() == [3, 4, 3, 5, 4, 2]
    paired = pd.read_csv(RESULTS / "elevation/trial_paired_elevation_magnitude.csv")
    assert paired.groupby("subset").low_minus_high_dB.apply(lambda x: (x > 0).sum()).tolist() == [12, 11]
    low = valid[valid.elevation_deg < 40]
    high = valid[valid.elevation_deg >= 40]
    assert (len(low), len(high)) == (138, 97)
    col = "B_minus_bracketing_baseline_median_dB"
    assert np.isclose(low[col].abs().median(), 1.225)
    assert np.isclose(high[col].abs().median(), .675)
    print("All core regression checks passed.")
