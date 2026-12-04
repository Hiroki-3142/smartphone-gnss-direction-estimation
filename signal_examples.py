"""Generate the representative measured-signal plots used in the report."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocessing import ROOT, load_recordings, load_phase_table, preprocess


def plot_signals(ax, recording, phases, selected):
    raw, _, duration = recording
    for constellation, svid, label, color in selected:
        samples = raw[(raw.const == constellation) & (raw.svid == svid)].sort_values("time")
        ax.plot(samples.time, samples.cn0, label=label, color=color, linewidth=1.5)
    for phase, (start, end) in phases.items():
        ax.axvspan(start, end, color="#ffd3aa" if phase == "B" else "#bfd8f4", alpha=.35)
        ax.text((start + end) / 2, .97, phase, transform=ax.get_xaxis_transform(), ha="center", va="top")
    ax.set(xlabel="Seconds from first positive GNSS Raw epoch", ylabel="C/N₀ (dB-Hz)", xlim=(0, duration + 3), ylim=(15, 52))
    ax.grid(alpha=.15)
    ax.legend(loc="lower right")


def run(recordings, phases, output):
    output.mkdir(parents=True, exist_ok=True)
    selected = [(6, 29, "Galileo E29", "#c2410c"), (1, 19, "GPS 19", "#9d174d"), (1, 6, "GPS 6", "#0f766e")]
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    plot_signals(ax, recordings["S_R3"], phases["S_R3"], selected)
    ax.set_title("South R3: selected south-sector signals")
    fig.savefig(output / "south_R3_selected_satellites.png", dpi=200)
    plt.close(fig)

    metrics = preprocess(recordings, phases)
    for trial in ("S_R1", "S_R2", "S_R3"):
        fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
        plot_signals(ax, recordings[trial], phases[trial], [(6, 29, "Galileo E29", "#185b80")])
        record = metrics[(metrics.trial == trial) & (metrics.constellation == "Galileo") & (metrics.svid == 29)].iloc[0]
        delta = record.B_minus_bracketing_baseline_median_dB
        timing = "inferred phases" if trial == "S_R2" else "observed laps"
        ax.set_title(f"{trial}: Galileo E29 | ΔC/N₀ = {delta:+.2f} dB ({timing})")
        fig.savefig(output / f"{trial}_E29.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "results/signals")
    args = parser.parse_args()
    run(load_recordings(args.raw_dir), load_phase_table(), args.output)
