"""Six rule-based direction estimators and report figures."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from preprocessing import ROOT, DIRECTIONS, TRIALS, angular_difference, comparable_signals

METHODS = {
    "M1": ("Signed attenuation", "signed_contrast_dB", "min"),
    "M2": ("Absolute change", "absolute_contrast_dB", "max"),
    "M3": ("Two strongest drops", "worst_two_dB", "min"),
    "M4": ("Approach / return", "rebound_contrast_dB", "max"),
    "M5": ("Low-elevation signed", "low_el_signed_dB", "min"),
    "M6": ("Low-elevation absolute", "low_el_abs_dB", "max"),
}
SECTOR_HALF_WIDTH = 45
ELEVATION_LIMIT = 40
MIN_SIGNALS = 2
DELTA = "B_minus_bracketing_baseline_median_dB"


def median_contrast(inside, outside):
    return float(np.nanmedian(inside) - np.nanmedian(outside))


def candidate_scores(metrics):
    rows = []
    for trial in TRIALS:
        group = metrics[metrics.trial == trial]
        for direction, angle in DIRECTIONS.items():
            in_sector = angular_difference(group.azimuth_deg, angle) <= SECTOR_HALF_WIDTH
            inside, outside = group[in_sector], group[~in_sector]
            if min(len(inside), len(outside)) < MIN_SIGNALS:
                raise ValueError(f"Insufficient full-band coverage: {trial}, {direction}")
            change_in, change_out = inside[DELTA].to_numpy(), outside[DELTA].to_numpy()
            # Average the two smallest changes after clipping positive values to zero.
            strongest_drops = np.minimum(np.sort(change_in)[:2], 0).mean()
            reversal_in = inside.return_transition_dB - inside.approach_transition_dB
            reversal_out = outside.return_transition_dB - outside.approach_transition_dB
            low_in = inside[inside.elevation_deg < ELEVATION_LIMIT][DELTA]
            low_out = outside[outside.elevation_deg < ELEVATION_LIMIT][DELTA]
            low_signed = low_absolute = np.nan
            if min(len(low_in), len(low_out)) >= MIN_SIGNALS:
                low_signed = median_contrast(low_in, low_out)
                low_absolute = median_contrast(low_in.abs(), low_out.abs())
            rows.append({"trial": trial, "candidate": direction,
                         "n_sector": len(inside), "n_low_sector": len(low_in),
                         "signed_contrast_dB": median_contrast(change_in, change_out),
                         "absolute_contrast_dB": median_contrast(abs(change_in), abs(change_out)),
                         "worst_two_dB": strongest_drops,
                         "rebound_contrast_dB": median_contrast(reversal_in, reversal_out),
                         "low_el_signed_dB": low_signed, "low_el_abs_dB": low_absolute})
    return pd.DataFrame(rows)


def predict(scores, method):
    _, field, objective = METHODS[method]
    rows = []
    for trial in TRIALS:
        candidates = scores[scores.trial == trial].dropna(subset=[field])
        # Stable sorting retains N, E, S, W order for exact ties.
        ranked = candidates.sort_values(field, ascending=objective == "min", kind="stable")
        predicted = ranked.iloc[0].candidate if len(ranked) else None
        gap = abs(ranked.iloc[0][field] - ranked.iloc[1][field]) if len(ranked) > 1 else np.nan
        rows.append({"trial": trial, "method": method, "prediction": predicted,
                     "correct": int(predicted == trial[0]), "winner_gap": gap})
    return pd.DataFrame(rows)


def plot_results(scores, predictions, summary, output):
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    labels = [f"{m} {METHODS[m][0]}" for m in summary.method]
    bars = ax.barh(labels, summary.correct, color=["#8c1515" if m == "M4" else "#16778c" for m in summary.method])
    ax.invert_yaxis()
    ax.axvline(3, color="#c78c31", linestyle="--", label="25% random-choice reference")
    ax.bar_label(bars, labels=[f"{r.correct}/{r.N} ({r.accuracy_pct:.1f}%)" for r in summary.itertuples()], padding=4)
    ax.set(xlim=(0, 7.5), xlabel="Correct classifications out of 12 trials", title="Direction classification accuracy")
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(output / "accuracy_comparison.png", dpi=200)
    plt.close(fig)

    order = ["N_R1", "E_R1", "S_R1", "W_R1", "S_R2", "N_R2", "W_R2", "E_R2", "E_R3", "N_R3", "W_R3", "S_R3"]
    matrix = scores.pivot(index="trial", columns="candidate", values="rebound_contrast_dB").loc[order, list(DIRECTIONS)]
    predicted = predictions[predictions.method == "M4"].set_index("trial").prediction
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    bound = np.nanmax(abs(matrix.to_numpy()))
    image = ax.imshow(matrix, cmap="RdBu_r", vmin=-bound, vmax=bound, aspect="auto")
    for i, trial in enumerate(order):
        for j, direction in enumerate(DIRECTIONS):
            value = matrix.iloc[i, j]
            ax.text(j, i, f"{value:.2f}" + (" *" if direction == trial[0] else ""),
                    ha="center", va="center", color="white" if abs(value) > bound * .65 else "black")
            if predicted[trial] == direction:
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False,
                                       edgecolor="#299447" if direction == trial[0] else "black", linewidth=2))
    ax.set_xticks(range(4), list(DIRECTIONS))
    ax.set_yticks(range(len(order)), order)
    ax.set(xlabel="Candidate direction", ylabel="Trial", title="M4: Approach-return reversal score (* actual direction)")
    fig.colorbar(image, ax=ax, label="Score (dB)")
    fig.savefig(output / "method4_heatmap.png", dpi=200)
    plt.close(fig)


def run(metrics, output):
    output.mkdir(parents=True, exist_ok=True)
    scores = candidate_scores(comparable_signals(metrics))
    predictions = pd.concat([predict(scores, method) for method in METHODS], ignore_index=True)
    summary = predictions.groupby("method", sort=False).agg(correct=("correct", "sum"), N=("correct", "size")).reset_index()
    summary["accuracy_pct"] = 100 * summary.correct / summary.N
    scores.to_csv(output / "candidate_scores.csv", index=False)
    predictions.to_csv(output / "predictions.csv", index=False)
    summary.to_csv(output / "accuracy.csv", index=False)
    plot_results(scores, predictions, summary, output)
    print(summary.to_string(index=False))
    return scores, predictions, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/satellite_metrics.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results/direction")
    args = parser.parse_args()
    run(pd.read_csv(args.input), args.output)
