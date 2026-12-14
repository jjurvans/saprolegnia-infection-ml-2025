"""Walk-forward hurdle GAM for daily infection estimates.

Overall:
    Reads daily water features and fish-removal records. For each calendar day,
    fits both GAM components using records strictly before that day:

    1. Logistic GAM: probability of a positive removal record.
    2. Gamma GAM: expected density on positive recorded days.

    Expected density is occurrence probability times positive density.
    Approximate model uncertainty is calculated from 200 coefficient draws.
    These intervals do not include every source of uncertainty.

    Recorded positive and zero outcomes are retained on recorded days. On
    unrecorded days, GAM estimates are used when enough earlier data exist.
    A zero-removal record is assumed to indicate no visible infection recorded.
    The combined presence column includes probabilities on unrecorded days;
    it is not a binary classification label.

    A forward-only low-density rule uses earlier records to calculate a
    threshold: the larger of one fish per median positive recorded volume and
    half the smallest recorded positive density. On an unrecorded day, the
    estimated density is set to zero if both that day and the preceding day
    are below their respective thresholds. This is a practical threshold, not
    a verified pool-specific detection limit. Raw estimates remain available.

    Fits require at least 15 earlier positive records, 10 zero records and
    15 positive densities. Failed fits and insufficient history remain blank.
    Warnings during GAM fitting are suppressed by this script. The GAM settings
    are fixed at 24 time splines, lambda 5; seven cyclic weekday splines,
    lambda 200. Settings were previously compared using development data.

Inputs beside this script in the repository root:
    WaterAnalysisAggregatedData.csv
    SaprolengiaInfections24_25.csv (Timestamp, Removed, Volume)

Outputs in forward_gam_24_splines_5_lambda:
    forward_gam_daily.csv
    forward_gam_with_water.csv
    forward_soft_labels_timeseries.png and .svg
    forward_infection_density_timeseries.png and .svg

This script fits 24 time splines. The supplied water
file was imputed over the full series; the merged file is for inspection and
not leakage-free water-data validation. The density figure shows the raw GAM
estimate and its model interval, not the low-density-adjusted estimate.

Dependencies: numpy, pandas, scipy, matplotlib, pygam.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.special import expit
from pygam import LogisticGAM, GammaGAM, s
import matplotlib.pyplot as plt
import scipy.sparse as sp

for cls in (sp.csr_matrix, sp.csc_matrix, sp.coo_matrix):
    if not hasattr(cls, 'A'):
        cls.A = property(cls.toarray)
        
DATA_FOLDER = Path(__file__).resolve().parent
OUTPUT_FOLDER = DATA_FOLDER / 'forward_gam_24_splines_5_lambda'
MIN_POSITIVE = 15
MIN_NEGATIVE = 10
MIN_POSITIVE_DENSITIES = 15
N_DRAWS = 200
RANDOM_SEED = 123

# Extract the GAM design matrix for coefficient simulations.
def design(model, x):
    m = model._modelmat(x)
    return m.toarray() if hasattr(m, 'toarray') else np.asarray(m)

# Draw coefficients from the fitted approximate covariance matrix.
def draws(model, rng):
    cov = np.asarray(model.statistics_['cov'])
    cov = (cov + cov.T) / 2
    val, vec = np.linalg.eigh(cov)
    cov = vec * np.maximum(val, 0) @ vec.T
    return rng.multivariate_normal(model.coef_, cov, size=N_DRAWS, check_valid='ignore')

# Read inputs, fit the forward models, and save data and figures.
def main():
    records = pd.read_csv(DATA_FOLDER / 'SaprolengiaInfections24_25.csv', dtype={'Timestamp': str})
    water = pd.read_csv(DATA_FOLDER / 'WaterAnalysisAggregatedData.csv', dtype={'Timestamp': str})
    for frame in (records, water):
        frame['Timestamp'] = pd.to_datetime(frame.Timestamp, format='mixed').dt.normalize()
        if frame.empty or frame.Timestamp.isna().any():
            raise ValueError('Both files require valid timestamps on every row.')
    if water.Timestamp.duplicated().any():
        raise ValueError('Expected one water record per day.')
    for col in ['Removed', 'Volume']:
        records[col] = pd.to_numeric(records[col], errors='coerce')
    if not np.isfinite(records.Removed).all() or records.Removed.lt(0).any():
        raise ValueError('Missing, negative or invalid Removed values require checking.')
    daily = records.groupby('Timestamp').agg(Removed=('Removed', 'sum'), Volume=('Volume', lambda x: x.sum(min_count=1)))
    start = min(records.Timestamp.min(), water.Timestamp.min())
    end = max(records.Timestamp.max(), water.Timestamp.max())
    calendar = pd.date_range(start, end, freq='D')
    data = daily.reindex(calendar)
    data.index.name = 'Timestamp'
    data['observed'] = data.Removed.notna()
    data['observed_presence'] = np.where(data.observed, (data.Removed > 0).astype(float), np.nan)
    data['observed_density'] = data['Removed'].div(data['Volume'].where(data['Volume'] > 0))
    zero_removal_days = data['Removed'].notna() & data['Removed'].eq(0)
    data.loc[zero_removal_days, 'observed_density'] = 0.0
    data['t'] = (data.index - start).days.astype(float)
    data['weekday'] = data.index.dayofweek.astype(float)
    rng = np.random.default_rng(RANDOM_SEED)
    output = []
    # Each day is predicted using only earlier logbook records.
    for i, (date, row) in enumerate(data.iterrows()):
        past = data.iloc[:i]
        obs = past[past.observed]
        positives = int((obs.Removed > 0).sum())
        negatives = int((obs.Removed == 0).sum())
        pos = obs[(obs.Removed > 0) & (obs.Volume > 0)].copy()
        result = {'Timestamp': date, 'observed_presence': row.observed_presence, 'observed_density': row.observed_density, 'historical_positive_days': positives, 'historical_zero_days': negatives, 'historical_positive_density_days': len(pos), 'gam_probability': np.nan, 'gam_probability_variance': np.nan, 'gam_density': np.nan, 'gam_density_variance': np.nan, 'gam_density_low': np.nan, 'gam_density_high': np.nan, 'status': 'insufficient_history'}
        if positives >= MIN_POSITIVE and negatives >= MIN_NEGATIVE and (len(pos) >= MIN_POSITIVE_DENSITIES):
            try:
                spec = lambda: s(0, n_splines=24, lam=5) + s(1, n_splines=7, lam=200, basis='cp', edge_knots=[0, 7])
                x = obs[['t', 'weekday']].to_numpy()
                x_pos = pos[['t', 'weekday']].to_numpy()
                x_pred = np.array([[row.t, row.weekday]])
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    occ = LogisticGAM(spec()).fit(x, (obs.Removed > 0).astype(int).to_numpy())
                    intensity = GammaGAM(spec()).fit(x_pos, (pos.Removed / pos.Volume).to_numpy())
                p = float(occ.predict_mu(x_pred)[0])
                rate = float(intensity.predict_mu(x_pred)[0])
                pp = expit(design(occ, x_pred) @ draws(occ, rng).T).ravel()
                rr = np.exp(np.clip(design(intensity, x_pred) @ draws(intensity, rng).T, -50, 50)).ravel()
                simulated = pp * rr
                result.update(gam_probability=p, gam_probability_variance=float(np.var(pp, ddof=1)), gam_density=p * rate, gam_density_variance=float(np.var(simulated, ddof=1)), gam_density_low=float(np.quantile(simulated, 0.025)), gam_density_high=float(np.quantile(simulated, 0.975)), status='ok')
            except Exception as exc:
                result['status'] = 'fit_error: ' + str(exc)[:180]
        # Calculate the threshold from earlier records only.
        valid_volumes = obs.loc[obs['Volume'].notna() & obs['Volume'].gt(0), 'Volume']
        positive_densities = (pos['Removed'] / pos['Volume']).dropna()
        if not valid_volumes.empty:
            one_fish_threshold = 1.0 / valid_volumes.median()
            if not positive_densities.empty:
                half_min_positive = 0.5 * positive_densities.min()
            else:
                half_min_positive = 0.0
            density_threshold = max(one_fish_threshold, half_min_positive)
        else:
            density_threshold = np.nan
        today_low = np.isfinite(result['gam_density']) and np.isfinite(density_threshold) and (result['gam_density'] < density_threshold)
        previous_low = len(output) > 0 and output[-1].get('below_density_threshold', False)
        result['density_threshold'] = density_threshold
        result['below_density_threshold'] = today_low
        result['gam_density_adjusted'] = result['gam_density']
        if not row.observed and today_low and previous_low:
            result['gam_density_adjusted'] = 0.0
        result['presence_for_analysis'] = row.observed_presence if row.observed else result['gam_probability']
        result['presence_source'] = 'observed' if row.observed else 'estimated_probability' if result['status'] == 'ok' else 'unavailable'
        result['density_for_analysis'] = row.observed_density if row.observed else result['gam_density_adjusted']
        result['density_source'] = ('observed' if np.isfinite(row.observed_density) else 'observed_volume_unavailable') if row.observed else 'estimated' if result['status'] == 'ok' else 'unavailable'
        output.append(result)
        if i % 30 == 0:
            print(f"{date.date()}: {result['status']}; past positive={positives}, zero={negatives}", flush=True)
    # Save the daily data and merge it with the supplied water features.
    result = pd.DataFrame(output)
    if result.status.str.startswith('fit_error').any():
        print('Check fit errors in forward_gam_daily.csv.')
    OUTPUT_FOLDER.mkdir(exist_ok=True)
    result.to_csv(OUTPUT_FOLDER / 'forward_gam_daily.csv', index=False)
    merged = water.merge(result, on='Timestamp', how='left', validate='one_to_one')
    merged.to_csv(OUTPUT_FOLDER / 'forward_gam_with_water.csv', index=False)
    print('\nModelling water-period counts:')
    print(merged.presence_source.value_counts(dropna=False).to_string())
    print('\nDensity source counts:')
    print(merged.density_source.value_counts(dropna=False).to_string())
    print('\nGAM status:')
    print(merged.status.value_counts(dropna=False).to_string())
    print('\nNOTE: the supplied aggregated water file was imputed over the full series;')
    print('the merged file is for inspection, not leakage-free validation.')
    # Save the occurrence and density figures.
    plt.rcParams.update({'font.family': ['DejaVu Sans'], 'font.size': 12, 'axes.labelsize': 12, 'legend.fontsize': 12, 'xtick.labelsize': 12, 'ytick.labelsize': 12})
    eff = result.observed_presence.notna()
    positive = result.observed_presence.eq(1)
    zero = result.observed_presence.eq(0)

    def shade(ax):
        missing = (~eff).reset_index(drop=True)
        runs = missing.ne(missing.shift(fill_value=False)).cumsum()
        first = True
        for _, grp in missing.groupby(runs):
            if grp.iloc[0]:
                ax.axvspan(result.Timestamp.iloc[grp.index[0]] - pd.Timedelta(hours=12), result.Timestamp.iloc[grp.index[-1]] + pd.Timedelta(hours=12), alpha=0.08, color='grey', label='No logbook record' if first else None, zorder=0)
                first = False
    fig, ax = plt.subplots(figsize=(14, 6))
    combined_probability = result.observed_presence.where(eff, result.gam_probability)
    ax.plot(result.Timestamp, combined_probability, '--', linewidth=2, label='Recorded label or forward-GAM probability')
    ax.scatter(result.loc[positive, 'Timestamp'], np.ones(positive.sum()), s=22, marker='^', color='orange', label='Observed positive', zorder=5)
    ax.scatter(result.loc[zero, 'Timestamp'], np.zeros(zero.sum()), s=22, facecolors='none', edgecolors='red', marker='o', label='Observed zero', zorder=7)
    shade(ax)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel('Date')
    ax.set_ylabel('Probability of positive')
    ax.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    fig.savefig(OUTPUT_FOLDER / 'forward_soft_labels_timeseries.png', dpi=200)
    fig.savefig(OUTPUT_FOLDER / 'forward_soft_labels_timeseries.svg')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(result.Timestamp, result.gam_density, '--', linewidth=2, label='Forward hurdle-GAM estimated density')
    ax.fill_between(result.Timestamp, result.gam_density_low.to_numpy(), result.gam_density_high.to_numpy(), alpha=0.2, label='Approximate 95% model interval')
    has_density = eff & result.observed_density.notna()
    ax.scatter(result.loc[has_density, 'Timestamp'], result.loc[has_density, 'observed_density'], s=26, color='orange', label='Observed infection density', zorder=6)
    ax.scatter(result.loc[zero, 'Timestamp'], np.zeros(zero.sum()), s=22, facecolors='none', edgecolors='red', marker='o', label='Recorded zero removals', zorder=7)
    ax.set_yscale('symlog', linthresh=0.1)
    shade(ax)
    ax.set_ylim(0, 50)
    ax.set_xlabel('Date')
    ax.set_ylabel('Infection density (fish per volume)')
    ax.legend(loc='upper left')
    plt.xticks(rotation=45)
    plt.tight_layout()
    fig.savefig(OUTPUT_FOLDER / 'forward_infection_density_timeseries.png', dpi=200)
    fig.savefig(OUTPUT_FOLDER / 'forward_infection_density_timeseries.svg')
    plt.close(fig)
    print('Saved original-style plots; density axis is limited to 0–50.')
    print('Results saved to:', OUTPUT_FOLDER)


if __name__ == '__main__':
    main()
