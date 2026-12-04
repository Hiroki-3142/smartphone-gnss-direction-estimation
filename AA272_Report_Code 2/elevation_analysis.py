"""Descriptive elevation, sector coverage, and baseline comparisons."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocessing import ROOT, DIRECTIONS, angular_difference, comparable_signals


def run(metrics, output):
    output.mkdir(parents=True, exist_ok=True)
    signals = comparable_signals(metrics)
    sectors = list(DIRECTIONS)
    # Actual direction is used only in retrospective diagnostics.
    # Nearest-sector bins are disjoint; candidate sectors include both endpoints.
    signals['delta_dB'] = signals.B_minus_bracketing_baseline_median_dB
    signals['baseline_dBHz'] = (signals.A1_median_dBHz + signals.A2_median_dBHz) / 2
    signals['baseline_drift_dB'] = signals.A2_median_dBHz - signals.A1_median_dBHz
    signals['nearest_sector'] = [sectors[int(np.argmin([angular_difference(a, DIRECTIONS[s]) for s in sectors]))] for a in signals.azimuth_deg]
    signals['person_sector_match'] = np.array([angular_difference(a, DIRECTIONS[d]) <= 45 for a, d in zip(signals.azimuth_deg, signals.direction)])
    signals['elevation_bin'] = pd.cut(signals.elevation_deg, [0, 20, 40, 90], right=False, labels=['Low <20°', 'Mid 20–<40°', 'High ≥40°'])
    signals['elevation_group'] = np.where(signals.elevation_deg < 40, 'Low <40°', 'High ≥40°')
    signals.to_csv(output / 'satellite_elevation_details.csv', index=False)
    by_trial = signals.groupby(['trial', 'nearest_sector', 'elevation_bin'], observed=True).agg(n_signals=('delta_dB', 'size'), baseline_median=('baseline_dBHz', 'median'), delta_median=('delta_dB', 'median'), abs_delta_median=('delta_dB', lambda x: np.median(np.abs(x))), baseline_drift_abs_median=('baseline_drift_dB', lambda x: np.median(np.abs(x))), A1_coverage_median=('A1_coverage', 'median'), B_coverage_median=('B_coverage', 'median'), A2_coverage_median=('A2_coverage', 'median')).reset_index()
    by_trial.to_csv(output / 'baseline_sector_elevation_by_trial.csv', index=False)
    pooled = signals.groupby(['nearest_sector', 'elevation_bin'], observed=True).agg(n_signal_trial_pairs=('baseline_dBHz', 'size'), baseline_median=('baseline_dBHz', 'median'), delta_median=('delta_dB', 'median'), median_abs_drift=('baseline_drift_dB', lambda x: np.median(np.abs(x))), n_trials_covered=('trial', 'nunique')).reset_index()
    pooled.to_csv(output / 'baseline_sector_elevation_summary.csv', index=False)
    rows = []
    for elev in ['Low <20°', 'Mid 20–<40°', 'High ≥40°']:
        for trial in sorted(signals.trial.unique()):
            subset = by_trial[(by_trial.trial == trial) & (by_trial.elevation_bin.astype(str) == elev)].set_index('nearest_sector')
            if 'E' in subset.index and 'W' in subset.index:
                east = subset.loc['E']
                west = subset.loc['W']
                rows.append({'trial': trial, 'elevation_bin': elev, 'n_E': int(east.n_signals), 'n_W': int(west.n_signals), 'median_baseline_E_minus_W_dBHz': float(east.baseline_median - west.baseline_median), 'e_baseline_dBHz': float(east.baseline_median), 'w_baseline_dBHz': float(west.baseline_median), 'at_least_2_each': int(east.n_signals >= 2 and west.n_signals >= 2)})
    east_west = pd.DataFrame(rows)
    east_west.to_csv(output / 'east_west_baseline_matched_elevation.csv', index=False)
    counts = []
    contrast_rows = []
    for trial in ['N_R1', 'E_R1', 'S_R1', 'W_R1', 'S_R2', 'W_R2', 'N_R2', 'E_R2', 'E_R3', 'N_R3', 'W_R3', 'S_R3']:
        alltr = signals[signals.trial == trial]
        for band, cond in [('Low <20°', alltr.elevation_deg < 20), ('Mid 20–<40°', (alltr.elevation_deg >= 20) & (alltr.elevation_deg < 40)), ('Low <40°', alltr.elevation_deg < 40), ('High ≥40°', alltr.elevation_deg >= 40), ('Very high ≥50°', alltr.elevation_deg >= 50)]:
            group = alltr[cond]
            inside = group[group.person_sector_match]
            outside = group[~group.person_sector_match]
            n_inside, n_outside = (len(inside), len(outside))
            available = n_inside >= 2 and n_outside >= 2
            contrast_rows.append({'trial': trial, 'actual_direction': trial[0], 'timing': 'INFERRED' if trial == 'S_R2' else 'OBSERVED', 'elevation_group': band, 'n_inside': n_inside, 'n_outside': n_outside, 'eligible_2_each': bool(available), 'signed_contrast_dB': float(inside.delta_dB.median() - outside.delta_dB.median()) if available else np.nan, 'absolute_contrast_dB': float(inside.delta_dB.abs().median() - outside.delta_dB.abs().median()) if available else np.nan, 'inside_delta_median_dB': float(inside.delta_dB.median()) if n_inside else np.nan, 'outside_delta_median_dB': float(outside.delta_dB.median()) if n_outside else np.nan, 'inside_baseline_median_dBHz': float(inside.baseline_dBHz.median()) if n_inside else np.nan, 'outside_baseline_median_dBHz': float(outside.baseline_dBHz.median()) if n_outside else np.nan})
        for band, cond in [('Low <40°', alltr.elevation_deg < 40), ('High ≥40°', alltr.elevation_deg >= 40), ('Very high ≥50°', alltr.elevation_deg >= 50)]:
            group = alltr[cond]
            counts_per_direction = {direction: int(np.sum(angular_difference(group.azimuth_deg, DIRECTIONS[direction]) <= 45)) for direction in sectors}
            eligible_all = all((x >= 2 for x in counts_per_direction.values()))
            entries = {'trial': trial, 'true_direction': trial[0], 'elevation_group': band, 'usable_signal_trial_pairs': len(group), **{'n_' + k: values for k, values in counts_per_direction.items()}, 'all_4_sector_eligible': eligible_all}
            if eligible_all:
                vals = {}
                for target in sectors:
                    same = group[angular_difference(group.azimuth_deg, DIRECTIONS[target]) <= 45]
                    outside = group[angular_difference(group.azimuth_deg, DIRECTIONS[target]) > 45]
                    vals[target] = float(same.delta_dB.median() - outside.delta_dB.median())
                entries['predicted_direction_signed'] = min(vals, key=vals.get)
                entries['correct_signed'] = entries['predicted_direction_signed'] == trial[0]
            else:
                entries['predicted_direction_signed'] = None
                entries['correct_signed'] = np.nan
            counts.append(entries)
    contrasts = pd.DataFrame(contrast_rows)
    contrasts.to_csv(output / 'true_sector_elevation_contrasts.csv', index=False)
    sector_counts = pd.DataFrame(counts)
    sector_counts.to_csv(output / 'elevation_only_classifier_coverage.csv', index=False)
    response = []
    for elev in ['Low <20°', 'Mid 20–<40°', 'High ≥40°']:
        for true in [True, False]:
            group = signals[(signals.elevation_bin.astype(str) == elev) & (signals.person_sector_match == true)]
            response.append({'elevation_group': elev, 'within_person_sector': true, 'n_signal_trial_pairs': len(group), 'n_trials': group.trial.nunique(), 'median_delta_dB': group.delta_dB.median() if len(group) else np.nan, 'median_abs_delta_dB': group.delta_dB.abs().median() if len(group) else np.nan, 'at_least_3dB_decrease_count': int((group.delta_dB <= -3).sum()), 'at_least_3dB_increase_count': int((group.delta_dB >= 3).sum()), 'baseline_median_dBHz': group.baseline_dBHz.median() if len(group) else np.nan})
    response = pd.DataFrame(response)
    response.to_csv(output / 'elevation_response_descriptive.csv', index=False)
    figure, ax = plt.subplots(figsize=(9.3, 4.5), layout='constrained')
    values = pooled.pivot(index='nearest_sector', columns='elevation_bin', values='baseline_median').reindex(index=sectors, columns=['Low <20°', 'Mid 20–<40°', 'High ≥40°'])
    sample_counts = pooled.pivot(index='nearest_sector', columns='elevation_bin', values='n_signal_trial_pairs').reindex(index=sectors, columns=['Low <20°', 'Mid 20–<40°', 'High ≥40°'])
    image = ax.imshow(values, cmap='viridis', vmin=26, vmax=48, aspect='auto')
    ax.set_xticks(range(3), values.columns)
    ax.set_yticks(range(4), [f'{s} sector' for s in sectors])
    ax.set_title('Ten-meter baseline C/N₀ by azimuth and elevation (descriptive)')
    for i in range(4):
        for j in range(3):
            value = values.iloc[i, j]
            count = sample_counts.iloc[i, j]
            ax.text(j, i, f'{value:.1f} dB-Hz\nn={int(count)}' if np.isfinite(value) else 'no data', ha='center', va='center', fontsize=11, color='white' if np.isfinite(value) and value < 38 else 'black')
    cbar = figure.colorbar(image, ax=ax, label='Median bracketed 10-m C/N₀ (dB-Hz)', shrink=0.9)
    figure.savefig(output / 'baseline_azimuth_elevation.png', dpi=190, bbox_inches='tight')
    plt.close(figure)
    figure, ax = plt.subplots(figsize=(11, 5.5), layout='constrained')
    order = ['N_R1', 'E_R1', 'S_R1', 'W_R1', 'S_R2', 'W_R2', 'N_R2', 'E_R2', 'E_R3', 'N_R3', 'W_R3', 'S_R3']
    for band, color, offset, marker in [('Low <40°', '#387bb6', -0.14, 'o'), ('High ≥40°', '#c78337', 0.14, 's')]:
        trial_rows = contrasts[contrasts.elevation_group == band].set_index('trial').reindex(order)
        for i, trial in enumerate(order):
            record = trial_rows.loc[trial]
            value = record.signed_contrast_dB
            if np.isfinite(value):
                ax.scatter(i + offset, value, marker=marker, s=83, color=color, zorder=3)
                ax.vlines(i + offset, 0, value, color=color, alpha=0.45, lw=2)
            else:
                ax.scatter(i + offset, 0, marker='x', color=color, s=38, alpha=0.65)
    ax.axhline(0, color='gray', lw=1)
    ax.set_xticks(range(len(order)), order, rotation=45, ha='right')
    ax.set_ylabel('Person-facing sector minus other satellites\nMedian ΔC/N₀ contrast (dB)')
    ax.set_title('True person-facing sector: low vs high elevation (≥2 signals in each group)')
    ax.scatter([], [], marker='o', s=75, color='#387bb6', label='Low <40°')
    ax.scatter([], [], marker='s', s=75, color='#c78337', label='High ≥40°')
    ax.scatter([], [], marker='x', color='gray', label='Not enough satellites')
    ax.legend(frameon=False, ncol=3)
    ax.grid(axis='y', alpha=0.15)
    figure.savefig(output / 'person_sector_low_vs_high.png', dpi=190, bbox_inches='tight')
    plt.close(figure)
    figure, (a, b) = plt.subplots(1, 2, figsize=(11.7, 5.9), layout='constrained')
    for ax, band in [(a, 'Low <40°'), (b, 'High ≥40°')]:
        df = sector_counts[sector_counts.elevation_group == band].set_index('trial').reindex(order)
        matrix = df[['n_N', 'n_E', 'n_S', 'n_W']].to_numpy(dtype=float)
        image = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=7, aspect='auto')
        ax.set_xticks(range(4), sectors)
        ax.set_yticks(range(len(order)), order)
        ax.set_title(band + ' (cells need ≥2 signals)')
        for i in range(len(order)):
            for j in range(4):
                ax.text(j, i, str(int(matrix[i, j])), ha='center', va='center', fontsize=10, color='white' if matrix[i, j] >= 5 else '#222')
    figure.suptitle('How many comparable satellite signals fall in each candidate direction?', fontsize=13)
    figure.savefig(output / 'sector_signal_counts_low_high.png', dpi=185, bbox_inches='tight')
    plt.close(figure)
    figure, ax = plt.subplots(figsize=(10.2, 5.1), layout='constrained')
    for label, color, marker in [('Mid 20–<40°', '#1a8296', 'o'), ('High ≥40°', '#c48641', 's'), ('Low <20°', '#7a689e', '^')]:
        band_rows = east_west[east_west.elevation_bin == label]
        for i, trial in enumerate(order):
            row = band_rows[band_rows.trial == trial]
            if not row.empty and row.iloc[0].at_least_2_each:
                record = row.iloc[0]
                ax.scatter(i, record.median_baseline_E_minus_W_dBHz, color=color, marker=marker, s=63, zorder=3)
    ax.axhline(0, color='gray', lw=1)
    ax.set_xticks(range(len(order)), order, rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.15)
    ax.set_ylabel('10-m baseline C/N₀: E minus W (dB-Hz)')
    ax.set_title('Elevation-matched E vs W baseline differences (≥2 signals in each sector)')
    for label, color, marker in [('Mid 20–<40°', '#1a8296', 'o'), ('High ≥40°', '#c48641', 's'), ('Low <20°', '#7a689e', '^')]:
        ax.scatter([], [], color=color, marker=marker, label=label)
    ax.legend(frameon=False, ncol=3)
    figure.savefig(output / 'east_west_paired_baselines.png', dpi=190, bbox_inches='tight')
    plt.close(figure)
    paired_magnitude = []
    for trial in order:
        for subset_name, sub in [('All comparable', signals[signals.trial == trial]), ('Outside actual person sector', signals[(signals.trial == trial) & ~signals.person_sector_match])]:
            group = sub.groupby('elevation_group').delta_dB.apply(lambda x: float(x.abs().median()))
            counts_by_group = sub.groupby('elevation_group').size()
            record = {'trial': trial, 'subset': subset_name, 'low_median_abs_change_dB': group.get('Low <40°', np.nan), 'high_median_abs_change_dB': group.get('High ≥40°', np.nan), 'n_low': counts_by_group.get('Low <40°', 0), 'n_high': counts_by_group.get('High ≥40°', 0)}
            record['low_minus_high_dB'] = record['low_median_abs_change_dB'] - record['high_median_abs_change_dB']
            paired_magnitude.append(record)
    paired_magnitude = pd.DataFrame(paired_magnitude)
    paired_magnitude.to_csv(output / 'trial_paired_elevation_magnitude.csv', index=False)
    figure, axes = plt.subplots(2, 1, figsize=(11.7, 7.8), sharex=True, layout='constrained')
    for ax, subset_name in zip(axes, ['All comparable', 'Outside actual person sector']):
        group = paired_magnitude[paired_magnitude.subset == subset_name].set_index('trial').loc[order]
        positions = np.arange(len(order))
        width = 0.32
        ax.bar(positions - width / 2, group.low_median_abs_change_dB, width, label='Low <40°', color='#387bb6')
        ax.bar(positions + width / 2, group.high_median_abs_change_dB, width, label='High ≥40°', color='#c78337')
        positive = int((group.low_minus_high_dB > 0).sum())
        valid = int(group.low_minus_high_dB.notna().sum())
        ax.set_title(f'{subset_name}: low elevation has larger |Δ| in {positive}/{valid} trials', fontsize=12)
        ax.set_ylabel('Median |ΔC/N₀| (dB)')
        ax.grid(axis='y', alpha=0.15)
        ax.legend(frameon=False)
    axes[-1].set_xticks(range(len(order)), order, rotation=45, ha='right')
    figure.suptitle('Measured C/N₀ change magnitude by elevation and trial', fontsize=14)
    figure.savefig(output / 'median_absolute_change_low_high_trials.png', dpi=180, bbox_inches='tight')
    plt.close(figure)
    figure, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), sharey=True, layout='constrained')
    for ax, trial in zip(axes, ['S_R1', 'S_R2', 'S_R3']):
        south_trial = signals[signals.trial == trial]
        other = south_trial[~south_trial.person_sector_match]
        near = south_trial[south_trial.person_sector_match]
        ax.scatter(other.elevation_deg, other.delta_dB, c='#7898AC', s=30, alpha=0.55, label='Other satellite azimuths')
        ax.scatter(near.elevation_deg, near.delta_dB, c='#C57840', s=62, alpha=0.95, label='South-facing satellites')
        ax.axvline(40, ls='--', color='gray', lw=1, alpha=0.7)
        ax.axhline(0, color='gray', lw=0.8, alpha=0.7)
        for record in near.itertuples():
            if record.svid == 29 and record.constellation == 'Galileo':
                ax.annotate(f'E29 ({record.elevation_deg:.0f}°, {record.delta_dB:+.1f} dB)', (record.elevation_deg, record.delta_dB), xytext=(8, 6), textcoords='offset points', fontsize=8.5)
        ax.set_title(trial + (' (timing inferred)' if trial == 'S_R2' else '') + f'\n{(near.elevation_deg < 40).sum()} South-sector signals below 40°')
        ax.set_xlabel('Satellite elevation (degrees)')
        ax.set_xlim(0, 90)
        ax.grid(alpha=0.12)
    axes[0].set_ylabel('B minus bracketed baseline C/N₀ (dB)')
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.05), ncol=2, frameon=False)
    figure.suptitle('South R1 / R2 / R3: different southern satellite geometries', fontsize=13)
    figure.savefig(output / 'south_trials_elevation_signal_change.png', dpi=190, bbox_inches='tight')
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/satellite_metrics.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results/elevation")
    args = parser.parse_args()
    run(pd.read_csv(args.input), args.output)
