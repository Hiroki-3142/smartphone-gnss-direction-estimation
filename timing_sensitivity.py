"""Test stopwatch offsets and alternative phase boundaries for South R2."""
import argparse
from pathlib import Path

import pandas as pd

from preprocessing import (ROOT, TRIALS, load_recordings, load_phase_table,
                           preprocess, satellite_metrics, comparable_signals)
from direction_estimation import candidate_scores, predict

KEYS = ["trial", "constellation", "svid"]
METHOD_NAMES = {"M1": "Attenuation", "M2": "Absolute change", "M4": "Approach-return reversal"}


def fixed_sample_metrics(trial, recordings, phases, original, shift):
    # Use the nominal satellite pool and geometry, then reapply the coverage filter.
    fresh = satellite_metrics(trial, recordings[trial], phases, shift)
    geometry = original.loc[original.trial == trial, KEYS + ["azimuth_deg", "elevation_deg"]]
    fresh = fresh.drop(columns=["azimuth_deg", "elevation_deg"]).merge(geometry, on=KEYS)
    return comparable_signals(fresh)


def run(recordings, phases, output):
    output.mkdir(parents=True, exist_ok=True)
    original = comparable_signals(preprocess(recordings, phases))
    rows = []
    for shift in (-1, 0, 1):
        updated = pd.concat([fixed_sample_metrics(t, recordings, phases[t], original, shift)
                             for t in TRIALS], ignore_index=True)
        scores = candidate_scores(updated)
        for method, name in METHOD_NAMES.items():
            pred = predict(scores, method)
            pred["method"] = name
            pred.insert(0, "shift_s", shift)
            rows.append(pred)
    clock = pd.concat(rows, ignore_index=True)
    clock.to_csv(output / "clock_shift_1s_predictions.csv", index=False)
    print(clock.groupby(["method", "shift_s"]).correct.sum().unstack().to_string())

    candidates = pd.read_csv(ROOT / "data/south_r2_candidates.csv")
    rows = []
    for candidate in candidates.itertuples():
        alternative = {p: (getattr(candidate, f"{p}_begin_s"), getattr(candidate, f"{p}_end_s"))
                       for p in ("A1", "B", "A2")}
        for shift in (-1, 0, 1):
            south = fixed_sample_metrics("S_R2", recordings, alternative, original, shift)
            updated = pd.concat([original[original.trial != "S_R2"], south], ignore_index=True)
            scores = candidate_scores(updated)
            for method, name in METHOD_NAMES.items():
                selected = predict(scores, method).set_index("trial").loc["S_R2"]
                rows.append({"scenario": candidate.scenario, "shift_s": shift,
                             "method": name, "prediction": selected.prediction,
                             "correct": selected.correct})
    alternatives = pd.DataFrame(rows)
    alternatives.to_csv(output / "south_R2_timing_alternatives.csv", index=False)
    print(alternatives.groupby(["method", "prediction"]).size().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "results/timing")
    args = parser.parse_args()
    run(load_recordings(args.raw_dir), load_phase_table(), args.output)
