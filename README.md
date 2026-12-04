# Smartphone GNSS Direction Estimation

Stanford AA 272 final project. This study evaluates six rule-based methods for estimating the direction of a nearby person using smartphone GNSS C/N0 measurements.

## Setup

Python 3.10 or newer is recommended. From the repository root, run:

```sh
python -m pip install -r requirements.txt
```

## Data

- `data/raw/`: 12 original GNSS Logger recordings (including location, timestamps, and sensor measurements).
- `data/observed_stopwatch_laps.csv`: recorded stopwatch laps for 11 trials.
- `data/phase_boundaries.csv`: phase boundaries used in the analysis.
- `data/south_r2_candidates.csv`: alternative timing configurations for S_R2, whose stopwatch record was unavailable.

## Run the analysis

```sh
python preprocessing.py
python direction_estimation.py
python elevation_analysis.py
python signal_examples.py
python timing_sensitivity.py
python phase_inference.py
python tests/check_results.py
```

Run these commands in order. The scripts save tables and plots to `results/`. The final command checks the core numerical results against the reference outputs. `phase_inference.py` reconstructs the S_R2 timing candidates without overwriting the input tables. Each analysis script supports `--help`.

The repository reproduces the core numerical analyses and selected plots; the experimental schematic and final report layout are separate.

