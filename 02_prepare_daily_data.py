"""Prepare daily water predictors and observed or forward-GAM hard labels.

Run 01_forward_gam.py first. Daily means use available measurements without
imputation. Bottom turbidity is averaged separately for each six-hour period.
Only dates within both the raw water span and the study period are included.

Recorded days retain their 0/1 outcomes and zero removals imply zero density.
Unrecorded days use adjusted GAM density and a presence label of 1 for
probabilities >= 0.5 or 0 otherwise. Missing probabilities leave labels blank.

Inputs relative to the repository root, beside this script:
    WaterAnalysisRawData.csv
    SaprolengiaInfections24_25.csv
    forward_gam_24_splines_5_lambda/forward_gam_daily.csv

Output (overwritten on rerun):
    combined_analysis_output/prepared_daily_data.csv

Dependencies: numpy, pandas.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_FOLDER = Path(__file__).resolve().parent
OUTPUT_FOLDER = DATA_FOLDER / 'combined_analysis_output'
GAM_FILE = DATA_FOLDER / 'forward_gam_24_splines_5_lambda' / 'forward_gam_daily.csv'
START_DATE, END_DATE = '2024-03-20', '2025-08-31'
THRESHOLD = 0.5
TURBIDITY = 'turbidity_bottom_FTUeq'
PERIODS = ['night', 'morning', 'afternoon', 'evening']


def read_data(path):
    data = pd.read_csv(path, dtype={'Timestamp': str})
    data['Timestamp'] = pd.to_datetime(data.Timestamp, format='mixed')
    if data.empty or data.Timestamp.isna().any():
        raise ValueError(f'{path.name} is empty or contains missing timestamps.')
    return data


def daily_water():
    raw = read_data(DATA_FOLDER / 'WaterAnalysisRawData.csv')
    raw['period'] = pd.cut(raw.Timestamp.dt.hour, [0, 6, 12, 18, 24],
                           labels=PERIODS, right=False)
    columns = raw.select_dtypes(include='number').columns.drop(TURBIDITY)
    day = pd.Grouper(key='Timestamp', freq='D')
    water = raw.groupby(day)[columns].mean()
    turb = (raw.groupby([day, 'period'], observed=True)[TURBIDITY]
            .mean().unstack().reindex(columns=PERIODS))
    water = water.join(turb.add_prefix(f'{TURBIDITY}_')).loc[START_DATE:END_DATE]
    if water.empty:
        raise ValueError('Raw water dates do not overlap the study period.')
    return water.reset_index()


def daily_gam():
    gam = read_data(GAM_FILE)
    gam['Timestamp'] = gam.Timestamp.dt.normalize()
    if gam.Timestamp.duplicated().any():
        raise ValueError('Duplicate GAM dates.')
    columns = ['gam_density_adjusted', 'gam_probability', 'gam_probability_variance']
    gam = gam[['Timestamp', *columns]].copy()
    for col in columns:
        gam[col] = pd.to_numeric(gam[col], errors='raise')
    if not gam.gam_probability.dropna().between(0, 1).all():
        raise ValueError('GAM probabilities must be between 0 and 1.')
    return gam.rename(columns={'gam_density_adjusted': 'gam_density'})


def daily_records():
    records = read_data(DATA_FOLDER / 'SaprolengiaInfections24_25.csv')
    records['Timestamp'] = records.Timestamp.dt.normalize()
    for col in ['Removed', 'Volume']:
        records[col] = pd.to_numeric(records[col], errors='coerce')
    if not np.isfinite(records.Removed).all() or records.Removed.lt(0).any():
        raise ValueError('Missing, invalid or negative Removed values.')
    return records.groupby('Timestamp', as_index=False).agg(
        removed=('Removed', 'sum'), volume=('Volume', lambda x: x.sum(min_count=1))
    )


def main():
    result = daily_water().merge(daily_gam(), on='Timestamp', how='left', validate='one_to_one')
    result = result.merge(daily_records(), on='Timestamp', how='left', validate='one_to_one')
    observed = result.removed.notna()
    estimated = ~observed & result.gam_probability.notna()

    # Retain recorded outcomes, including zeros and unknown positive-day densities.
    result['observed_presence'] = np.where(observed, result.removed.gt(0).astype(float), np.nan)
    result['observed_density'] = result.removed / result.volume.where(result.volume.gt(0))
    result.loc[result.removed.eq(0), 'observed_density'] = 0.0
    result['combined_density'] = result.observed_density.where(observed, result.gam_density)
    result['combined_presence'] = result.observed_presence
    result.loc[estimated, 'combined_presence'] = (
        result.loc[estimated, 'gam_probability'].ge(THRESHOLD).astype(float)
    )
    result['outcome_source'] = np.select(
        [observed, estimated], ['observed', 'forward_gam'], default='unavailable'
    )

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_FOLDER / 'prepared_daily_data.csv'
    result.to_csv(output, index=False)
    print('Saved:', output)
    print('\nOutcome sources:\n', result.outcome_source.value_counts(dropna=False).to_string())
    print('\nPresence labels:\n', result.combined_presence.value_counts(dropna=False).to_string())
    missing = result.loc[estimated, 'gam_probability_variance'].isna().sum()
    print('\nEstimated days without GAM probability variance:', missing)
    print('Water values are not imputed. GAM presence threshold:', THRESHOLD)


if __name__ == '__main__':
    main()
