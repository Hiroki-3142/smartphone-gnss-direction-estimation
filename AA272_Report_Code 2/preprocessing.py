"""Extract satellite-level C/N0 statistics from Android GNSS Logger recordings."""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DIRECTIONS = {"N": 0, "E": 90, "S": 180, "W": 270}
TRIALS = ["N_R1", "E_R1", "S_R1", "W_R1", "S_R2", "W_R2", "N_R2", "E_R2", "E_R3", "N_R3", "W_R3", "S_R3"]
CONSTELLATIONS = {1: "GPS", 6: "Galileo"}
FREQUENCY = 1575420030
FREQUENCY_TOLERANCE = 15000
TRIM = 3.0
TRANSITION_WINDOW = 12.0
MIN_COVERAGE = 0.65
PHASES = ("A1", "B", "A2")


def angular_difference(azimuth, center):
    return np.abs((np.asarray(azimuth) - center + 180) % 360 - 180)


def load_phase_table(path=ROOT / "data/phase_boundaries.csv"):
    table = pd.read_csv(path)
    return {trial: {r.phase: (r.begin_elapsed_s, r.end_elapsed_s)
                    for r in group.itertuples()}
            for trial, group in table.groupby("trial")}


def load_recordings(raw_dir):
    recordings = {}
    for path in sorted(Path(raw_dir).glob("gnss_log_*.txt")):
        match = re.search(r"(?:^|_)([NESW])_(R[123])(?:_|\.|$)", path.name)
        if not match:
            continue
        trial = "_".join(match.groups())
        if trial in recordings:
            raise ValueError(f"Duplicate recording: {trial}")
        raw, status = [], []
        with path.open(encoding="utf-8") as file:
            for line in file:
                fields = line.rstrip("\n").split(",")
                try:
                    if fields[0] == "Raw":
                        time, constellation, svid = int(fields[1]), int(fields[28]), int(fields[11])
                        frequency, cn0 = float(fields[22]), float(fields[16])
                        if cn0 > 0:
                            raw.append((time, constellation, svid, frequency, cn0))
                    elif fields[0] == "Status" and fields[1]:
                        time, constellation, svid = int(fields[1]), int(fields[4]), int(fields[5])
                        frequency, cn0, azimuth, elevation = map(float, fields[6:10])
                        if cn0 > 0 and elevation > 0:
                            status.append((time, constellation, svid, frequency, azimuth, elevation))
                except (ValueError, IndexError):
                    continue
        raw = pd.DataFrame(raw, columns=["utc", "const", "svid", "frequency", "cn0"])
        status = pd.DataFrame(status, columns=["utc", "const", "svid", "frequency", "azimuth", "elevation"])
        start = raw.utc.min()
        duration = (raw.utc.max() - start) / 1000
        for table in (raw, status):
            table["time"] = (table.utc - start) / 1000
        # Raw uses a strict frequency bound; Status includes the boundary.
        raw = raw[raw.const.isin(CONSTELLATIONS) & ((raw.frequency - FREQUENCY).abs() < FREQUENCY_TOLERANCE)]
        status = status[status.const.isin(CONSTELLATIONS) & ((status.frequency - FREQUENCY).abs() <= FREQUENCY_TOLERANCE)]
        recordings[trial] = (raw, status, duration)
    if set(recordings) != set(TRIALS):
        raise ValueError(f"Missing trials: {set(TRIALS) - set(recordings)}")
    return recordings


def phase_median(time, cn0, start, end, min_samples=1):
    samples = cn0[(time >= start) & (time <= end)]
    return float(np.median(samples)) if len(samples) >= min_samples else np.nan


def phase_coverage(time, start, end):
    expected = np.arange(int(np.ceil(start)), int(np.floor(end)) + 1)
    present = np.unique(np.rint(time).astype(int))
    return float(np.isin(expected, present).mean()) if len(expected) else np.nan


def satellite_metrics(trial, recording, phases, shift=0):
    raw, status, _ = recording
    start, end = phases["B"]
    geometry = (status[status.time.between(start + TRIM, end - TRIM)]
                .groupby(["const", "svid"])[["azimuth", "elevation"]].median())
    trimmed = {p: (a + shift + TRIM, b + shift - TRIM)
               for p, (a, b) in phases.items()}
    rows = []
    for (constellation, svid), group in raw.groupby(["const", "svid"]):
        time, cn0 = group.time.to_numpy(), group.cn0.to_numpy()
        medians = {p: phase_median(time, cn0, *trimmed[p]) for p in PHASES}
        coverage = {p: phase_coverage(time, *trimmed[p]) for p in PHASES}
        a1_end = trimmed["A1"][1]
        b_start, b_end = trimmed["B"]
        a2_start = trimmed["A2"][0]
        approach = (phase_median(time, cn0, b_start, b_start + TRANSITION_WINDOW, 6)
                    - phase_median(time, cn0, a1_end - TRANSITION_WINDOW, a1_end, 6))
        retreat = (phase_median(time, cn0, a2_start, a2_start + TRANSITION_WINDOW, 6)
                   - phase_median(time, cn0, b_end - TRANSITION_WINDOW, b_end, 6))
        key = (constellation, svid)
        az, el = geometry.loc[key] if key in geometry.index else (np.nan, np.nan)
        rows.append({"trial": trial, "direction": trial[0],
                     "phase_timing": "IMPUTED" if trial == "S_R2" else "OBSERVED",
                     "constellation": CONSTELLATIONS[constellation], "svid": svid,
                     "azimuth_deg": round(az, 1), "elevation_deg": round(el, 1),
                     **{f"{p}_median_dBHz": medians[p] for p in PHASES},
                     "B_minus_bracketing_baseline_median_dB": medians["B"] - (medians["A1"] + medians["A2"]) / 2,
                     **{f"{p}_coverage": coverage[p] for p in PHASES},
                     "all_phases_coverage_65pct": int(all(v >= MIN_COVERAGE for v in coverage.values())),
                     "approach_transition_dB": approach, "return_transition_dB": retreat})
    return pd.DataFrame(rows)


def comparable_signals(metrics):
    return metrics.loc[metrics.all_phases_coverage_65pct.eq(1)
                       & metrics.azimuth_deg.notna() & metrics.elevation_deg.notna()].copy()


def preprocess(recordings, phases):
    return pd.concat([satellite_metrics(trial, recordings[trial], phases[trial])
                      for trial in TRIALS], ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "results/satellite_metrics.csv")
    args = parser.parse_args()
    metrics = preprocess(load_recordings(args.raw_dir), load_phase_table())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output, index=False)
    print(f"{len(comparable_signals(metrics))} comparable satellite-trial pairs")
