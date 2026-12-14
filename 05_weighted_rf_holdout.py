"""Fit final random forests and evaluate a later temporal holdout.

Run after 02_prepare_daily_data.py. Both arms use the same calibration dates
and are scored on the same recorded holdout dates.

Inputs relative to the repository root:
    combined_analysis_output/prepared_daily_data.csv
    WaterAnalysisRawData.csv (header only)
    TestFinal.csv (semicolon-separated daily water predictors)
    NewInfectionDensity.csv (semicolon-separated Timestamp and InfectionDensity)

Outputs in combined_analysis_output/weighted_final_rf:
    Predictions, inner scores, features, holdout metrics, JSON summary and
    fitted model per arm, plus holdout_metrics_both_arms.csv. Reruns replace
    these files. Script 4 uses separate filenames.

After excluding the first 28 days, the earlier 80% of development days are
used for fitting and the remaining days for calibration. Two chronological
inner splits select RF settings and 10, 20, 30, 40 or 50 features by mean
Brier score. Each split refits the median imputer and weighted RF, LightGBM
and XGBoost selectors on its training rows.

Recorded days have unit weight. Estimated labels in the combined arm receive
the median estimated training variance divided by their own variance, capped
at one. Both variances are floored at 1e-6. This heuristic does not fully
propagate GAM uncertainty. Low variance near 0.5 can still yield uncertain labels.

Logistic calibration uses recorded outcomes and the logit of clipped RF
probabilities. Holdout metrics compare both RF versions with seasonal and
constant baselines trained on earlier recorded days. Scoring is unweighted.

The GAM settings were selected across development. The holdout was examined
previously. Verify prior processing of TestFinal.csv. Outer validation is
performed separately in Script 4.

Dependencies: numpy, pandas, scipy, scikit-learn, lightgbm, xgboost, joblib.
"""

from pathlib import Path
import hashlib
import json
import re
import warnings
import numpy as np
import pandas as pd
import joblib
from scipy.special import logit
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
from sklearn.model_selection import TimeSeriesSplit
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

DATA_FOLDER = Path(__file__).resolve().parent
INPUT = DATA_FOLDER / 'combined_analysis_output' / 'prepared_daily_data.csv'
OUT = DATA_FOLDER / 'combined_analysis_output' / 'weighted_final_rf'
MAX_LAG, SPACING, SEED = 28, 14, 42
K_OPTIONS = [10, 20, 30, 40, 50]
CALIBRATION_FRACTION = 0.20
MIN_VARIANCE = 1e-6
OUT.mkdir(parents=True, exist_ok=True)


def rf(variant):
    if variant == 2:  # original manuscript RF settings
        return RandomForestClassifier(
            n_estimators=1000,
            max_depth=3,
            min_samples_leaf=4,
            min_samples_split=2,
            max_features=0.5,
            bootstrap=True,
            criterion='gini',
            random_state=SEED,
            n_jobs=-1,
        )
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=[3, 5][variant],
        min_samples_leaf=4,
        max_features=0.5,
        random_state=SEED,
        n_jobs=-1,
    )


def selectors():
    return [
        rf(0),
        LGBMClassifier(
            n_estimators=150,
            max_depth=3,
            num_leaves=7,
            min_child_samples=4,
            verbosity=-1,
            random_state=SEED,
            n_jobs=1,
        ),
        XGBClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            min_child_weight=1,
            colsample_bytree=0.5,
            eval_metric='logloss',
            random_state=SEED,
            n_jobs=1,
        ),
    ]


def training_weights(frame, indices, arm):
    source = frame.loc[indices, 'outcome_source']
    if not source.isin(['observed', 'forward_gam']).all():
        raise ValueError('A training row has no valid outcome source.')
    weights = np.ones(len(indices), dtype=float)
    estimated = source.eq('forward_gam').to_numpy()
    if arm == 'observed_only' and estimated.any():
        raise ValueError('Observed-only training unexpectedly includes estimated days.')
    if not estimated.any():
        return weights, None
    variances = pd.to_numeric(frame.loc[indices, 'gam_probability_variance'], errors='coerce').to_numpy(
        dtype=float
    )
    v = variances[estimated]
    if not np.isfinite(v).all() or (v < 0).any():
        raise ValueError('Estimated training days have missing, non-finite or negative GAM variance.')
    reference = max(float(np.median(v)), MIN_VARIANCE)
    weights[estimated] = np.minimum(1.0, reference / np.maximum(v, MIN_VARIANCE))
    return weights, reference


def spaced_order(names, importance):
    chosen, used = [], {}
    for i in np.argsort(-importance, kind='stable'):
        match = re.match(r'^(.*)_(lag|mean|std)(\d+)$', names[i])
        if match is None:
            continue
        key, day = (match.group(1), match.group(2)), int(match.group(3))
        if any(abs(day - old) <= SPACING for old in used.get(key, [])):
            continue
        chosen.append(int(i))
        used.setdefault(key, []).append(day)
    return chosen


def fit_selection(X, indices, labels, weights, later):
    imp = SimpleImputer(strategy='median', keep_empty_features=True)
    a = imp.fit_transform(X.iloc[indices])
    b = imp.transform(X.iloc[later])
    importance = []
    for model in selectors():
        model.fit(a, labels, sample_weight=weights)
        v = np.asarray(model.feature_importances_, dtype=float)
        span = v.max() - v.min()
        importance.append((v - v.min()) / span if span > 0 else np.zeros_like(v))
    return imp, a, b, spaced_order(X.columns, np.mean(importance, axis=0))


def scores(y, p):
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y, p >= 0.5, labels=[0, 1]).ravel()
    both = np.unique(y).size == 2
    return {
        'n': len(y),
        'positive': int(y.sum()),
        'negative': int(len(y) - y.sum()),
        'brier': float(brier_score_loss(y, p)),
        'log_loss': float(log_loss(y, np.clip(p, 1e-12, 1 - 1e-12), labels=[0, 1])),
        'roc_auc': float(roc_auc_score(y, p)) if both else None,
        'average_precision': float(average_precision_score(y, p)) if both else None,
        'sensitivity': float(tp / (tp + fn)) if tp + fn else None,
        'specificity': float(tn / (tn + fp)) if tn + fp else None,
    }


df = pd.read_csv(INPUT, parse_dates=['Timestamp']).sort_values('Timestamp').reset_index(drop=True)
input_sha256 = hashlib.sha256(INPUT.read_bytes()).hexdigest()
required = [
    'Timestamp',
    'observed_presence',
    'combined_presence',
    'outcome_source',
    'gam_probability_variance',
]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f'Prepared data lack required columns: {missing}')
if df.Timestamp.duplicated().any() or not df.Timestamp.diff().dropna().eq(pd.Timedelta(days=1)).all():
    raise ValueError('Prepared data must have one row per consecutive calendar day.')
for col in ['observed_presence', 'combined_presence']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
    if (df[col].notna() & ~df[col].isin([0, 1])).any():
        raise ValueError(f'Invalid binary labels: {col}')

# Only original water columns can become predictors. The prepared file's
# GAM outcomes/variances cannot accidentally enter the feature matrix.
raw_cols = pd.read_csv(DATA_FOLDER / 'WaterAnalysisRawData.csv', nrows=0).columns.tolist()
cols = [c for c in raw_cols if c not in ['Timestamp', 'turbidity_bottom_FTUeq']]
cols += [f'turbidity_bottom_FTUeq_{p}' for p in ['night', 'morning', 'afternoon', 'evening']]
test = pd.read_csv(DATA_FOLDER / 'TestFinal.csv', sep=';', parse_dates=['Timestamp']).sort_values(
    'Timestamp'
)
for frame, name in [(df, 'prepared data'), (test, 'TestFinal.csv')]:
    absent = [c for c in cols if c not in frame.columns]
    if absent:
        raise ValueError(f'{name} lacks water features: {absent}')
test = test[test.Timestamp > df.Timestamp.max()]
if test.empty:
    raise ValueError('No later rows in TestFinal.csv.')
water = (
    pd.concat([df[['Timestamp'] + cols], test[['Timestamp'] + cols]], ignore_index=True)
    .sort_values('Timestamp')
    .reset_index(drop=True)
)
if water.Timestamp.duplicated().any() or not water.Timestamp.diff().dropna().eq(pd.Timedelta(days=1)).all():
    raise ValueError('Development and holdout water dates must be unique and consecutive.')
water[cols] = water[cols].apply(pd.to_numeric, errors='coerce')
pieces = []
for k in range(1, MAX_LAG + 1):
    pieces.append(water[cols].shift(k).add_suffix(f'_lag{k}'))
past = water[cols].shift(1)
for k in range(1, MAX_LAG + 1):
    pieces.append(past.rolling(k, min_periods=1).mean().add_suffix(f'_mean{k}'))
    pieces.append(past.rolling(k, min_periods=1).std(ddof=0).add_suffix(f'_std{k}'))
X = pd.concat(pieces, axis=1).replace([np.inf, -np.inf], np.nan)
angle = 2 * np.pi * (water.Timestamp.dt.dayofyear.to_numpy() - 1) / 365.25
season = np.column_stack([np.sin(angle), np.cos(angle)])
development = np.arange(MAX_LAG, len(df))
split = int(len(development) * (1 - CALIBRATION_FRACTION))
fit_days, cal_days = development[:split], development[split:]
cal = cal_days[df.loc[cal_days, 'observed_presence'].notna().to_numpy()]
ycal = df.loc[cal, 'observed_presence'].astype(int).to_numpy()
if len(cal) == 0 or np.unique(ycal).size < 2:
    raise ValueError('Calibration days do not contain both recorded classes.')

truth = pd.read_csv(DATA_FOLDER / 'NewInfectionDensity.csv', sep=';')
truth['Timestamp'] = pd.to_datetime(truth.Timestamp, dayfirst=True, errors='coerce')
truth['density'] = pd.to_numeric(
    truth.InfectionDensity.astype(str).str.replace(',', '.', regex=False), errors='coerce'
)
if truth.Timestamp.isna().any() or truth.density.isna().any() or truth.Timestamp.duplicated().any():
    raise ValueError('Check holdout date, density and duplicate entries.')
new_idx = np.arange(len(df), len(water))
dates = water.Timestamp.iloc[new_idx].reset_index(drop=True)
new = pd.DataFrame({'Timestamp': dates}).merge(
    truth[['Timestamp', 'density']], on='Timestamp', how='left', validate='one_to_one'
)
new['observed_presence'] = np.where(new.density.notna(), (new.density > 0).astype(float), np.nan)
matched = new.observed_presence.notna().to_numpy()
if not matched.any():
    raise ValueError('No observed holdout dates match the water data.')
ytest = new.loc[matched, 'observed_presence'].astype(int).to_numpy()
obs_fit = fit_days[df.loc[fit_days, 'observed_presence'].notna().to_numpy()]
yobs = df.loc[obs_fit, 'observed_presence'].astype(int).to_numpy()
if np.unique(yobs).size < 2:
    raise ValueError('Recorded baseline training outcomes do not contain both classes.')
season_model = LogisticRegression(C=1, random_state=SEED).fit(season[obs_fit], yobs)
season_p = season_model.predict_proba(season[new_idx])[:, 1]
constant_p = np.full(len(new_idx), yobs.mean())
all_summaries = []

for ARM, label in [('combined', 'combined_presence'), ('observed_only', 'observed_presence')]:
    print(f'\nSelecting weighted RF for {ARM}...', flush=True)
    candidates = {(k, variant): [] for k in K_OPTIONS for variant in [0, 1, 2]}
    selection = []
    for fold, (a, b) in enumerate(TimeSeriesSplit(n_splits=2, gap=0).split(fit_days), 1):
        train_days, val_days = fit_days[a], fit_days[b]
        train = train_days[df.loc[train_days, label].notna().to_numpy()]
        val = val_days[df.loc[val_days, 'observed_presence'].notna().to_numpy()]
        y = df.loc[train, label].astype(int).to_numpy()
        yy = df.loc[val, 'observed_presence'].astype(int).to_numpy()
        if len(train) == 0 or len(val) == 0 or np.unique(y).size < 2:
            raise ValueError(f'{ARM} inner fold {fold} lacks training classes or recorded validation days.')
        weights, reference = training_weights(df, train, ARM)
        _, a, b, ranking = fit_selection(X, train, y, weights, val)
        if len(ranking) < max(K_OPTIONS):
            raise ValueError('Not enough spaced features.')
        for k, variant in candidates:
            model = rf(variant)
            model.fit(a[:, ranking[:k]], y, sample_weight=weights)
            value = brier_score_loss(yy, model.predict_proba(b[:, ranking[:k]])[:, 1])
            candidates[(k, variant)].append(value)
            selection.append(
                {
                    'inner_fold': fold,
                    'k': k,
                    'variant': variant,
                    'brier': value,
                    'training_n': len(train),
                    'validation_n': len(val),
                    'variance_reference': reference,
                }
            )
        print(f'  Finished inner fold {fold}', flush=True)
    best = min(candidates, key=lambda x: (np.mean(candidates[x]), x[0], x[1]))
    train = fit_days[df.loc[fit_days, label].notna().to_numpy()]
    y = df.loc[train, label].astype(int).to_numpy()
    weights, reference = training_weights(df, train, ARM)
    imp, a, b, ranking = fit_selection(X, train, y, weights, cal)
    chosen = ranking[: best[0]]
    base = rf(best[1])
    base.fit(a[:, chosen], y, sample_weight=weights)
    raw_cal = np.clip(base.predict_proba(b[:, chosen])[:, 1], 1e-6, 1 - 1e-6)
    # Match the earlier final script. Small calibration samples may produce
    # very extreme probabilities; report both before and after calibration.
    calibrator = LogisticRegression(C=1e6, solver='lbfgs').fit(logit(raw_cal).reshape(-1, 1), ycal)
    raw = np.clip(base.predict_proba(imp.transform(X.iloc[new_idx])[:, chosen])[:, 1], 1e-6, 1 - 1e-6)
    calibrated = calibrator.predict_proba(logit(raw).reshape(-1, 1))[:, 1]
    prediction = new.copy()
    prediction['uncalibrated_probability'] = raw
    prediction['calibrated_probability'] = calibrated
    prediction['seasonal_probability'] = season_p
    prediction['constant_probability'] = constant_p
    summary = {
        'arm': ARM,
        'model': 'RF',
        'k': best[0],
        'variant': best[1],
        'input_sha256': input_sha256,
        'fit_start': str(df.Timestamp.iloc[fit_days[0]].date()),
        'fit_end': str(df.Timestamp.iloc[fit_days[-1]].date()),
        'cal_start': str(df.Timestamp.iloc[cal_days[0]].date()),
        'cal_end': str(df.Timestamp.iloc[cal_days[-1]].date()),
        'training_n': len(train),
        'estimated_training_n': int(df.loc[train, 'outcome_source'].eq('forward_gam').sum()),
        'training_weight_min': float(weights.min()),
        'training_weight_median': float(np.median(weights)),
        'training_variance_reference': reference,
        'cal_n': len(cal),
        'cal_positive': int(ycal.sum()),
        'cal_negative': int(len(ycal) - ycal.sum()),
        'inner_brier': float(np.mean(candidates[best])),
    }
    metrics = []
    for name, p in [
        ('RF_uncalibrated', raw),
        ('RF_calibrated', calibrated),
        ('seasonal', season_p),
        ('constant', constant_p),
    ]:
        metrics.append({'arm': ARM, 'model': name, **scores(ytest, p[matched])})
    prediction.to_csv(OUT / f'rf_predictions_{ARM}.csv', index=False)
    pd.DataFrame(selection).to_csv(OUT / f'rf_inner_selection_{ARM}.csv', index=False)
    pd.DataFrame({'feature': X.columns[chosen]}).to_csv(OUT / f'rf_features_{ARM}.csv', index=False)
    pd.DataFrame(metrics).to_csv(OUT / f'holdout_metrics_{ARM}.csv', index=False)
    (OUT / f'rf_summary_{ARM}.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    joblib.dump(
        {
            'forest': base,
            'imputer': imp,
            'calibrator': calibrator,
            'selected_indices': chosen,
            'feature_columns': X.columns.tolist(),
            'summary': summary,
        },
        OUT / f'rf_model_{ARM}.joblib',
    )
    all_summaries.extend(metrics)
    print(json.dumps(summary, indent=2))
    print(pd.DataFrame(metrics).round(4).to_string(index=False), flush=True)

pd.DataFrame(all_summaries).to_csv(OUT / 'holdout_metrics_both_arms.csv', index=False)
print('\nSaved:', OUT)
print('The combined weights are a heuristic; this does not fully propagate uncertainty.')
print(
    'Check TestFinal.csv preprocessing and rerun weighted outer validation before making validation claims.'
)
