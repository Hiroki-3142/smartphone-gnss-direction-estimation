"""Reconstruct South R2 phase templates using observed stopwatch laps and log durations."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing import ROOT, load_recordings


def bounds(laps):
    edges = np.cumsum([0, *laps])
    return {p: (edges[i], edges[i + 1]) for p, i in zip(("A1", "B", "A2"), (1, 3, 5))}


def infer_candidates(recordings, laps):
    excess = [sum(values) - recordings[trial][2] for trial, values in laps.items()]
    total = recordings["S_R2"][2] + np.median(excess)
    west2 = np.array(laps["W_R2"], dtype=float)
    west1 = np.array(laps["W_R1"], dtype=float)
    weight = (total - west2.sum()) / (west1.sum() - west2.sum())
    primary = (1 - weight) * west2 + weight * west1
    extra_final = west2.copy()
    extra_final[6] += total - extra_final.sum()
    extra_initial = west2.copy()
    extra_initial[0] += total - extra_initial.sum()

    def scale_buffers(values):
        adjusted = np.array(values, dtype=float)
        buffer_indices = [0, 2, 4, 6]
        adjusted[buffer_indices] *= (total - adjusted[[1, 3, 5]].sum()) / adjusted[buffer_indices].sum()
        return adjusted

    return {"A_W_R2_extra_final": extra_final,
            "B_adjacent_interpolation_PRIMARY": primary,
            "C_S_R3_adjusted": scale_buffers(laps["S_R3"]),
            "D_W_R2_extra_initial": extra_initial,
            "E_W_R1_adjusted": scale_buffers(west1)}


def run(recordings, output):
    table = pd.read_csv(ROOT / "data/observed_stopwatch_laps.csv")
    laps = {trial: group.sort_values("lap").duration_s.tolist() for trial, group in table.groupby("trial")}
    candidates = infer_candidates(recordings, laps)
    rows = []
    for name, values in candidates.items():
        row = {"scenario": name}
        for phase, (start, end) in bounds(values).items():
            row[f"{phase}_begin_s"] = round(float(start), 2)
            row[f"{phase}_end_s"] = round(float(end), 2)
        rows.append(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(output, index=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "results/reconstructed_south_r2_candidates.csv")
    args = parser.parse_args()
    run(load_recordings(args.raw_dir), args.output)
